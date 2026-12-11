#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <limits>
#include <future>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/exceptions.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace
{
    struct Waypoint2D
    {
        double x;
        double y;
        double yaw;
    };
    struct PersonCandidate
    {
        double x{0.0};
        double y{0.0};
        double z{0.0};
        int count{0};
    };

    geometry_msgs::msg::Quaternion yawToQuaternion(double yaw)
    {
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        geometry_msgs::msg::Quaternion msg_q;
        msg_q.x = q.x();
        msg_q.y = q.y();
        msg_q.z = q.z();
        msg_q.w = q.w();
        return msg_q;
    }
} // namespace

class WarehouseSearchNode : public rclcpp::Node
{
public:
    using NavigateToPose = nav2_msgs::action::NavigateToPose;
    using GoalHandleNav = rclcpp_action::ClientGoalHandle<NavigateToPose>;

    WarehouseSearchNode()
        : Node("warehouse_search_node"),
          tf_buffer_(this->get_clock()),
          tf_listener_(tf_buffer_)
    {
        this->declare_parameter<std::string>("detections_topic", "/detector");
        this->declare_parameter<std::string>("depth_topic", "/rgbd_camera/depth_image");
        this->declare_parameter<std::string>("camera_info_topic", "/rgbd_camera/camera_info");
        this->declare_parameter<std::string>("markers_topic", "/detected_people_markers");
        this->declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
        this->declare_parameter<std::string>("nav_action_name", "navigate_to_pose");
        this->declare_parameter<std::string>("map_frame", "map");
        this->declare_parameter<std::string>("base_frame", "base_link");
        this->declare_parameter<double>("merge_distance", 0.6);
        this->declare_parameter<double>("spin_angle_rad", 6.283153);
        this->declare_parameter<double>("spin_speed_rad_s", 0.8);
        this->declare_parameter<bool>("enable_navigation", true);
        this->declare_parameter<std::vector<double>>("waypoints_x", {1.0, 4.0, 4.0, 1.0});
        this->declare_parameter<std::vector<double>>("waypoints_y", {1.0, 1.0, 4.0, 4.0});
        this->declare_parameter<std::vector<double>>("waypoints_yaw", {0.0, 1.57, 3.14, -1.57});

        detections_topic_ = this->get_parameter("detections_topic").as_string();
        depth_topic_ = this->get_parameter("depth_topic").as_string();
        camera_info_topic_ = this->get_parameter("camera_info_topic").as_string();
        markers_topic_ = this->get_parameter("markers_topic").as_string();
        cmd_vel_topic_ = this->get_parameter("cmd_vel_topic").as_string();
        nav_action_name_ = this->get_parameter("nav_action_name").as_string();
        map_frame_ = this->get_parameter("map_frame").as_string();
        base_frame_ = this->get_parameter("base_frame").as_string();
        merge_distance_ = this->get_parameter("merge_distance").as_double();
        spin_angle_rad_ = this->get_parameter("spin_angle_rad").as_double();
        spin_speed_rad_s_ = this->get_parameter("spin_speed_rad_s").as_double();
        enable_navigation_ = this->get_parameter("enable_navigation").as_bool();

        const auto wx = this->get_parameter("waypoints_x").as_double_array();
        const auto wy = this->get_parameter("waypoints_y").as_double_array();
        const auto wyaw = this->get_parameter("waypoints_yaw").as_double_array();
        const size_t n_wp = std::min({wx.size(), wy.size(), wyaw.size()});
        for (size_t i = 0; i < n_wp; ++i)
        {
            waypoints_.push_back(Waypoint2D{wx[i], wy[i], wyaw[i]});
        }

        auto sensor_qos = rclcpp::SensorDataQoS();
        cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            camera_info_topic_, sensor_qos,
            std::bind(&WarehouseSearchNode::cameraInfoCallback, this, std::placeholders::_1));
        depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            depth_topic_, sensor_qos,
            std::bind(&WarehouseSearchNode::depthCallback, this, std::placeholders::_1));
        detections_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            detections_topic_, 10,
            std::bind(&WarehouseSearchNode::detectionsCallback, this, std::placeholders::_1));
        marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(markers_topic_, 10);
        cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);

        if (enable_navigation_)
        {
            nav_client_ = rclcpp_action::create_client<NavigateToPose>(this, nav_action_name_);
        }

        search_thread_ = std::thread(&WarehouseSearchNode::runSearchRoutine, this);
    }

    ~WarehouseSearchNode() override
    {
        search_done_.store(true);
        if (search_thread_.joinable())
        {
            search_thread_.join();
        }
    }

private:
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(data_mutex_);
        camera_info_ = *msg;
        has_camera_info_.store(true);
    }

    void depthCallback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (msg->width == 0 || msg->height == 0 || msg->data.empty())
        {
            return;
        }
        std::lock_guard<std::mutex> lock(data_mutex_);
        depth_buffer_.push_back(*msg);
        while (depth_buffer_.size() > 30)
        {
            depth_buffer_.pop_front();
        }
    }

    bool findClosestDepthLocked(const rclcpp::Time &target_time, sensor_msgs::msg::Image &out_depth) const
    {
        if (depth_buffer_.empty())
        {
            return false;
        }
        double best_diff = 0.20;
        bool found = false;
        for (const auto &img : depth_buffer_)
        {
            rclcpp::Time img_time(img.header.stamp);
            if (img_time.get_clock_type() != target_time.get_clock_type())
            {
                continue;
            }
            double diff = std::abs((img_time - target_time).seconds());
            if (diff <= best_diff)
            {
                best_diff = diff;
                out_depth = img;
                found = true;
            }
        }
        return found;
    }

    static double extractDepthAtPixel(const sensor_msgs::msg::Image &depth_img, int u, int v)
    {
        if (u < 0 || v < 0 || u >= static_cast<int>(depth_img.width) || v >= static_cast<int>(depth_img.height))
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (depth_img.encoding == "32FC1")
        {
            const size_t row_bytes = depth_img.step > 0 ? depth_img.step : depth_img.width * sizeof(float);
            const size_t offset = static_cast<size_t>(v) * row_bytes + static_cast<size_t>(u) * sizeof(float);
            if (offset + sizeof(float) > depth_img.data.size())
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            float val = 0.0f;
            std::memcpy(&val, &depth_img.data[offset], sizeof(float));
            return static_cast<double>(val);
        }

        if (depth_img.encoding == "16UC1")
        {
            const size_t row_bytes = depth_img.step > 0 ? depth_img.step : depth_img.width * sizeof(uint16_t);
            const size_t offset = static_cast<size_t>(v) * row_bytes + static_cast<size_t>(u) * sizeof(uint16_t);
            if (offset + sizeof(uint16_t) > depth_img.data.size())
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            uint16_t raw_mm = 0;
            std::memcpy(&raw_mm, &depth_img.data[offset], sizeof(uint16_t));
            return static_cast<double>(raw_mm) * 0.001;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    double computeCentralBoxMedianDepth(const sensor_msgs::msg::Image &depth_img, double cx, double cy, double size_x, double size_y) const
    {
        const double half_w = 0.225 * size_x;
        const double half_h = 0.225 * size_y;

        const int u_min = std::max(0, static_cast<int>(std::floor(cx - half_w)));
        const int u_max = std::min(static_cast<int>(depth_img.width) - 1, static_cast<int>(std::ceil(cx + half_w)));
        const int v_min = std::max(0, static_cast<int>(std::floor(cy - half_h)));
        const int v_max = std::min(static_cast<int>(depth_img.height) - 1, static_cast<int>(std::ceil(cy + half_h)));

        std::vector<double> valid_depths;
        for (int v = v_min; v <= v_max; ++v)
        {
            for (int u = u_min; u <= u_max; ++u)
            {
                double d = extractDepthAtPixel(depth_img, u, v);
                if (std::isfinite(d) && d > 0.15 && d < 15.0)
                {
                    valid_depths.push_back(d);
                }
            }
        }
        if (valid_depths.empty())
        {
            return -1.0;
        }

        const size_t mid = valid_depths.size() / 2;
        std::nth_element(valid_depths.begin(), valid_depths.begin() + mid, valid_depths.end());
        double median = valid_depths[mid];
        if (valid_depths.size() % 2 == 0)
        {
            auto max_it = std::max_element(valid_depths.begin(), valid_depths.begin() + mid);
            median = 0.5 * (*max_it + median);
        }
        return median;
    }

    void detectionsCallback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        if (search_done_.load())
        {
            return;
        }

        sensor_msgs::msg::CameraInfo cam_info;
        sensor_msgs::msg::Image depth_img;
        {
            std::lock_guard<std::mutex> lock(data_mutex_);
            if (!has_camera_info_.load())
            {
                return;
            }
            cam_info = camera_info_;
            rclcpp::Time stamp(msg->header.stamp);
            if (!findClosestDepthLocked(stamp, depth_img))
            {
                return;
            }
        }

        const double fx = cam_info.k[0];
        const double fy = cam_info.k[4];
        const double cx_cam = cam_info.k[2];
        const double cy_cam = cam_info.k[5];
        if (fx <= 0.0 || fy <= 0.0)
        {
            return;
        }

        const std::string optical_frame = !cam_info.header.frame_id.empty() ? cam_info.header.frame_id : msg->header.frame_id;
        const rclcpp::Time stamp(msg->header.stamp);

        bool updated_any = false;

        for (const auto &det : msg->detections)
        {
            const double u = det.bbox.center.position.x;
            const double v = det.bbox.center.position.y;
            const double box_w = det.bbox.size_x;
            const double box_h = det.bbox.size_y;

            const double depth_m = computeCentralBoxMedianDepth(depth_img, u, v, box_w, box_h);
            if (depth_m <= 0.0)
            {
                continue;
            }

            geometry_msgs::msg::PointStamped pt_cam;
            pt_cam.header.stamp = stamp;
            pt_cam.header.frame_id = optical_frame;
            pt_cam.point.x = ((u - cx_cam) * depth_m) / fx;
            pt_cam.point.y = ((v - cy_cam) * depth_m) / fy;
            pt_cam.point.z = depth_m;

            geometry_msgs::msg::PointStamped pt_map;
            try
            {
                auto tf = tf_buffer_.lookupTransform(map_frame_, optical_frame, stamp, rclcpp::Duration::from_seconds(0.2));
                tf2::doTransform(pt_cam, pt_map, tf);
            }
            catch (const tf2::TransformException &ex)
            {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "TF transform failed: %s", ex.what());
                continue;
            }
            std::lock_guard<std::mutex> lock(people_mutex_);
            mergeDetectionLocked(pt_map.point.x, pt_map.point.y, pt_map.point.z);
            updated_any = true;
        }
        if (updated_any)
        {
            publishMarkers();
        }
    }

    void mergeDetectionLocked(double x, double y, double z)
    {
        for (auto &person : candidates_)
        {
            const double dx = person.x - x;
            const double dy = person.y - y;
            const double dz = person.z - z;
            const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (dist <= merge_distance_)
            {
                const double new_count = static_cast<double>(person.count + 1);
                person.x = (person.x * person.count + x) / new_count;
                person.y = (person.y * person.count + y) / new_count;
                person.z = (person.z * person.count + z) / new_count;
                person.count += 1;
                return;
            }
        }
        candidates_.push_back(PersonCandidate{x, y, z, 1});
    }

    void publishMarkers()
    {
        visualization_msgs::msg::MarkerArray array_msg;
        rclcpp::Time now = this->now();

        std::lock_guard<std::mutex> lock(people_mutex_);
        int id = 0;
        for (const auto &person : candidates_)
        {
            if (person.count < 2)
            {
                continue;
            }

            visualization_msgs::msg::Marker marker;
            marker.header.frame_id = map_frame_;
            marker.header.stamp = now;
            marker.ns = "people";
            marker.id = id++;
            marker.type = visualization_msgs::msg::Marker::CYLINDER;
            marker.action = visualization_msgs::msg::Marker::ADD;
            marker.pose.position.x = person.x;
            marker.pose.position.y = person.y;
            marker.pose.position.z = 0.5;
            marker.pose.orientation.w = 1.0;
            marker.scale.x = 0.4;
            marker.scale.y = 0.4;
            marker.scale.z = 1.0;
            marker.color.r = 0.1f;
            marker.color.g = 0.9f;
            marker.color.b = 0.2f;
            marker.color.a = 0.85f;
            marker.lifetime = rclcpp::Duration::from_seconds(0.0);

            array_msg.markers.push_back(marker);
        }
        marker_pub_->publish(array_msg);
    }

    bool getCurrentMapPose(Waypoint2D &out_pose)
    {
        try
        {
            auto tf = tf_buffer_.lookupTransform(
                map_frame_, base_frame_, tf2::TimePointZero,
                std::chrono::milliseconds(500));
            out_pose.x = tf.transform.translation.x;
            out_pose.y = tf.transform.translation.y;
            const auto &q = tf.transform.rotation;
            out_pose.yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
            return true;
        }
        catch (const tf2::TransformException &ex)
        {
            RCLCPP_WARN(this->get_logger(), "Could not read starting pose: (%s --> %s): %s", map_frame_.c_str(), base_frame_.c_str(), ex.what());
            return false;
        }
    }

    bool navigateToWaypoint(const Waypoint2D &wp)
    {
        if (!enable_navigation_ || !nav_client_)
        {
            return true;
        }
        if (!nav_client_->wait_for_action_server(std::chrono::seconds(2)))
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "Nav2 action server '%s' not available; skipping motion goal.", nav_action_name_.c_str());
            return false;
        }

        NavigateToPose::Goal goal_msg;
        goal_msg.pose.header.frame_id = map_frame_;
        goal_msg.pose.header.stamp = this->now();
        goal_msg.pose.pose.position.x = wp.x;
        goal_msg.pose.pose.position.y = wp.y;
        goal_msg.pose.pose.position.z = 0.0;
        goal_msg.pose.pose.orientation = yawToQuaternion(wp.yaw);

        auto goal_future = nav_client_->async_send_goal(goal_msg);
        if (goal_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
        {
            RCLCPP_WARN(this->get_logger(), "Timed out waiting for Nav2 goal acceptance.");
            return false;
        }

        auto goal_handle = goal_future.get();
        if (!goal_handle)
        {
            RCLCPP_WARN(this->get_logger(), "Nav2 goal rejected.");
            return false;
        }

        auto result_future = nav_client_->async_get_result(goal_handle);
        while (rclcpp::ok() && !search_done_.load())
        {
            if (result_future.wait_for(std::chrono::milliseconds(200)) == std::future_status::ready)
            {
                auto wrapped = result_future.get();
                return wrapped.code == rclcpp_action::ResultCode::SUCCEEDED;
            }
        }
        return false;
    }

    void spinInPlace()
    {
        if (std::abs(spin_angle_rad_) < 1e-3 || std::abs(spin_speed_rad_s_) < 1e-3)
        {
            return;
        }
        const double dir = (spin_angle_rad_ >= 0.0) ? 1.0 : -1.0;
        const double angular_z = dir * std::abs(spin_speed_rad_s_);
        const double total_duration_s = std::abs(spin_angle_rad_) / std::abs(spin_speed_rad_s_);

        auto start = std::chrono::steady_clock::now();
        rclcpp::Rate rate(20);
        while (rclcpp::ok() && !search_done_.load())
        {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (elapsed >= total_duration_s)
            {
                break;
            }
            geometry_msgs::msg::Twist cmd;
            cmd.angular.z = angular_z;
            cmd_vel_pub_->publish(cmd);
            rate.sleep();
        }
        stopRobot();
    }

    void stopRobot()
    {
        geometry_msgs::msg::Twist stop_cmd;
        cmd_vel_pub_->publish(stop_cmd);
    }

    void runSearchRoutine()
    {
        while (rclcpp::ok() && !has_camera_info_.load())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        Waypoint2D start_pose{0.0, 0.0, 0.0};
        const bool has_start = getCurrentMapPose(start_pose);

        for (size_t i = 0; i < waypoints_.size() && rclcpp::ok(); ++i)
        {
            const auto &wp = waypoints_[i];
            RCLCPP_INFO(this->get_logger(), "Navigating to waypoint %zu: (%.2f, %.2f, %.2f)", i + 1, wp.x, wp.y, wp.yaw);
            navigateToWaypoint(wp);
            RCLCPP_INFO(this->get_logger(), "Spinning at waypoint %zu...", i + 1);
            spinInPlace();
        }

        if (has_start && rclcpp::ok())
        {
            RCLCPP_INFO(this->get_logger(), "Returning to starting pose (%.2f, %.2f, %.2f)...", start_pose.x, start_pose.y, start_pose.yaw);
            navigateToWaypoint(start_pose);
        }

        search_done_.store(true);
        stopRobot();
        publishMarkers();
        printFinalPeopleList();
    }

    void printFinalPeopleList()
    {
        std::lock_guard<std::mutex> lock(people_mutex_);
        std::cout << "\n=== Confirmed People Found (>= 2 detections) ===\n";
        int confirmed = 0;
        for (const auto &p : candidates_)
        {
            if (p.count >= 2)
            {
                ++confirmed;
                std::cout << "Person " << confirmed
                          << ": map=(" << std::fixed << std::setprecision(2)
                          << p.x << ", " << p.y << ", " << p.z << ")"
                          << " | detections=" << p.count << "\n";
            }
        }
        if (confirmed == 0)
        {
            std::cout << "No confirmed people found.\n";
        }
        std::cout << "===============================================\n"
                  << std::flush;
    }

    std::string detections_topic_;
    std::string depth_topic_;
    std::string camera_info_topic_;
    std::string markers_topic_;
    std::string cmd_vel_topic_;
    std::string nav_action_name_;
    std::string map_frame_;
    std::string base_frame_;
    double merge_distance_{0.6};
    double spin_angle_rad_{6.2831853};
    double spin_speed_rad_s_{0.8};
    bool enable_navigation_{true};

    std::vector<Waypoint2D> waypoints_;

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    std::mutex data_mutex_;
    sensor_msgs::msg::CameraInfo camera_info_;
    std::atomic<bool> has_camera_info_{false};
    std::deque<sensor_msgs::msg::Image> depth_buffer_;

    std::mutex people_mutex_;
    std::vector<PersonCandidate> candidates_;

    std::thread search_thread_;
    std::atomic<bool> search_done_{false};
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<WarehouseSearchNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}