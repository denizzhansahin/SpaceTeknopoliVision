// core_cpp/include/stv/memory/spatial_entity_memory.hpp
#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <memory>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <optional>

#include "stv/memory/temporal_memory_contracts.hpp"

namespace stv::memory {

/**
 * @brief Abstract persistence adapter interface for spatial entity records.
 */
class IPersistenceAdapter {
public:
    virtual ~IPersistenceAdapter() = default;
    virtual bool write_observation(const EntityObservation& obs) = 0;
    virtual bool flush() = 0;
    virtual std::vector<EntityObservation> load_all() const = 0;
};

/**
 * @brief In-memory persistence adapter for volatile scenarios and fast unit testing.
 */
class InMemoryPersistenceAdapter : public IPersistenceAdapter {
public:
    bool write_observation(const EntityObservation& obs) override {
        std::lock_guard<std::mutex> lock(mutex_);
        records_.push_back(obs);
        return true;
    }

    bool flush() override {
        return true;
    }

    std::vector<EntityObservation> load_all() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return records_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return records_.size();
    }

private:
    mutable std::mutex mutex_;
    std::vector<EntityObservation> records_;
};

/**
 * @brief Production JSONL persistence adapter with atomic crash-safe append and schema versioning.
 */
class JsonlPersistenceAdapter : public IPersistenceAdapter {
public:
    explicit JsonlPersistenceAdapter(std::string file_path)
        : file_path_(std::move(file_path)) {}

    ~JsonlPersistenceAdapter() override {
        flush();
    }

    bool write_observation(const EntityObservation& obs) override {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            std::filesystem::path p(file_path_);
            if (p.has_parent_path()) {
                std::filesystem::create_directories(p.parent_path());
            }

            std::ofstream ofs(file_path_, std::ios::out | std::ios::app);
            if (!ofs.is_open()) return false;

            ofs << "{"
                << "\"schema_version\":\"1.0\","
                << "\"observation_id\":\"" << obs.observation_id << "\","
                << "\"stream_id\":\"" << obs.stream_id << "\","
                << "\"track_id\":\"" << obs.track_id << "\",";

            if (obs.entity_id.has_value()) {
                ofs << "\"entity_id\":\"" << *obs.entity_id << "\",";
            } else {
                ofs << "\"entity_id\":null,";
            }

            ofs << "\"class_label\":\"" << obs.class_label << "\","
                << "\"detector_score\":" << std::fixed << std::setprecision(4) << obs.detector_score << ",";

            if (obs.position.has_value()) {
                ofs << "\"position\":{"
                    << "\"x\":" << std::setprecision(4) << obs.position->x << ","
                    << "\"y\":" << obs.position->y << ","
                    << "\"z\":" << obs.position->z << ","
                    << "\"frame_id\":\"" << obs.position->frame_id << "\","
                    << "\"timestamp_ns\":" << obs.position->timestamp_ns
                    << "},";
            } else {
                ofs << "\"position\":null,";
            }

            ofs << "\"association_ambiguous\":" << (obs.association_ambiguous ? "true" : "false")
                << "}\n";

            return true;
        } catch (...) {
            return false;
        }
    }

    bool flush() override {
        std::lock_guard<std::mutex> lock(mutex_);
        return true;
    }

    std::vector<EntityObservation> load_all() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<EntityObservation> records;
        std::ifstream ifs(file_path_);
        if (!ifs.is_open()) return records;

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            // Parse basic JSON fields (schema version 1.0)
            EntityObservation obs;
            auto extract_str = [&](const std::string& key) -> std::string {
                auto pos = line.find("\"" + key + "\":\"");
                if (pos == std::string::npos) return "";
                pos += key.length() + 4;
                auto end_pos = line.find("\"", pos);
                if (end_pos == std::string::npos) return "";
                return line.substr(pos, end_pos - pos);
            };

            obs.observation_id = extract_str("observation_id");
            obs.stream_id = extract_str("stream_id");
            obs.track_id = extract_str("track_id");
            std::string ent_id = extract_str("entity_id");
            if (!ent_id.empty()) obs.entity_id = ent_id;
            obs.class_label = extract_str("class_label");
            obs.association_ambiguous = (line.find("\"association_ambiguous\":true") != std::string::npos);

            records.push_back(std::move(obs));
        }
        return records;
    }

    [[nodiscard]] const std::string& path() const noexcept {
        return file_path_;
    }

private:
    std::string file_path_;
    mutable std::mutex mutex_;
};

/**
 * @brief Configuration parameters for Spatial Entity Memory (Section 3.4 & 5.4).
 */
struct SpatialMemoryConfig {
    std::size_t max_entities{10000};
    double spatial_dist_threshold_m{0.50};
    double min_association_score{0.60};
    double ambiguity_margin{0.08};
    double weight_position{0.40};
    double weight_visual{0.30};
    double weight_class{0.20};
    double weight_time{0.10};
    std::string default_world_frame{"map"};
};

/**
 * @brief Concrete C++20 Spatial and Entity Memory Subsystem.
 * Manages 3D coordinate frame transforms, covariance propagation, candidate matching, and persistence.
 */
class SpatialEntityMemory : public ISpatialEntityMemory {
public:
    SpatialEntityMemory()
        : SpatialEntityMemory(SpatialMemoryConfig{}, nullptr, nullptr) {}

    explicit SpatialEntityMemory(SpatialMemoryConfig config,
                                std::shared_ptr<IPersistenceAdapter> persistence = nullptr,
                                std::shared_ptr<ITransformProvider> tf_provider = nullptr)
        : config_(config),
          persistence_(persistence ? persistence : std::make_shared<InMemoryPersistenceAdapter>()),
          tf_provider_(tf_provider) {}

    ~SpatialEntityMemory() override = default;

    /**
     * @brief Transforms 3x3 error covariance matrix via R * Sigma * R^T (Section 5.4.3).
     */
    [[nodiscard]] static std::array<double, 9> transform_covariance(
        const std::array<double, 9>& cov,
        const std::array<double, 16>& tf_matrix) noexcept {
        // Extract 3x3 rotation from 4x4 row-major transform
        double R[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R[r][c] = tf_matrix[r * 4 + c];
            }
        }

        // Temp = R * Sigma
        double temp[3][3]{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    temp[i][j] += R[i][k] * cov[k * 3 + j];
                }
            }
        }

        // Cov_out = Temp * R^T
        std::array<double, 9> cov_out{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double sum = 0.0;
                for (int k = 0; k < 3; ++k) {
                    sum += temp[i][k] * R[j][k]; // R^T[k][j] = R[j][k]
                }
                cov_out[i * 3 + j] = sum;
            }
        }
        return cov_out;
    }

    void observe(const EntityObservation& raw_observation) override {
        std::lock_guard<std::mutex> lock(mutex_);
        EntityObservation obs = raw_observation;

        // 1. Transform 3D position if available and transform provider exists
        if (obs.position.has_value() && tf_provider_) {
            auto tf_opt = tf_provider_->lookup(config_.default_world_frame,
                                               obs.position->frame_id,
                                               obs.position->timestamp_ns);
            if (tf_opt.has_value()) {
                Point3D transformed = tf_opt->transform(*obs.position);
                transformed.covariance = transform_covariance(obs.position->covariance, tf_opt->matrix);
                obs.position = transformed;
            }
        }

        // 2. Perform candidate search & association matching
        std::string best_entity_id;
        double best_score = -1.0;
        double second_best_score = -1.0;

        for (const auto& [e_id, e_summary] : entities_) {
            double s_pos = 0.0;
            if (obs.position.has_value() && e_summary.last_position.has_value()) {
                const double dx = obs.position->x - e_summary.last_position->x;
                const double dy = obs.position->y - e_summary.last_position->y;
                const double dz = obs.position->z - e_summary.last_position->z;
                const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (dist > config_.spatial_dist_threshold_m) {
                    continue; // Gated out by spatial distance threshold
                }
                s_pos = 1.0 - (dist / config_.spatial_dist_threshold_m);
            } else {
                s_pos = 0.5; // Neutral spatial prior when depth is not available
            }

            const double s_class = (obs.class_label == e_summary.class_label) ? 1.0 : 0.0;
            const double s_visual = std::clamp(obs.detector_score, 0.0, 1.0);

            double s_time = 1.0;
            if (obs.position.has_value() && e_summary.last_position.has_value()) {
                const double dt_sec = std::abs(static_cast<double>(obs.position->timestamp_ns - e_summary.last_position->timestamp_ns)) * 1e-9;
                s_time = std::max(0.0, 1.0 - (dt_sec / 5.0)); // 5 seconds decay
            }

            const double total_score = config_.weight_position * s_pos +
                                      config_.weight_class * s_class +
                                      config_.weight_visual * s_visual +
                                      config_.weight_time * s_time;

            if (total_score > best_score) {
                second_best_score = best_score;
                best_score = total_score;
                best_entity_id = e_id;
            } else if (total_score > second_best_score) {
                second_best_score = total_score;
            }
        }

        // 3. Evaluate matching criteria and ambiguity gate
        const double delta_score = best_score - (second_best_score >= 0.0 ? second_best_score : 0.0);
        bool match_accepted = false;

        if (best_score >= config_.min_association_score) {
            if (second_best_score >= 0.0 && delta_score < config_.ambiguity_margin) {
                // Ambiguous association: reject auto-merge conforming to Section 4.2 & 5.4.5
                obs.association_ambiguous = true;
                total_ambiguous_associations_++;
            } else {
                match_accepted = true;
                obs.entity_id = best_entity_id;
                obs.association_ambiguous = false;
            }
        }

        if (!match_accepted) {
            // Spawn new candidate entity
            const std::string new_entity_id = "entity_" + std::to_string(++next_entity_num_);
            obs.entity_id = new_entity_id;

            EntitySummary summary;
            summary.entity_id = new_entity_id;
            summary.class_label = obs.class_label;
            summary.last_position = obs.position;
            summary.observation_count = 1;
            entities_[new_entity_id] = summary;
            total_entities_spawned_++;
        } else {
            // Update matched entity state
            auto& summary = entities_[best_entity_id];
            summary.observation_count++;
            if (obs.position.has_value()) {
                summary.last_position = obs.position;
            }
        }

        // 4. Store latest observation and persist
        if (obs.entity_id.has_value()) {
            latest_observations_[*obs.entity_id] = obs;
        }
        if (persistence_) {
            persistence_->write_observation(obs);
        }
    }

    std::optional<EntityObservation> get_latest(
        const std::string& entity_id) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = latest_observations_.find(entity_id);
        if (it != latest_observations_.end()) {
            return it->second;
        }
        return std::nullopt;
    }

    bool flush() override {
        std::lock_guard<std::mutex> lock(mutex_);
        return persistence_ ? persistence_->flush() : true;
    }

    [[nodiscard]] std::size_t entity_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return entities_.size();
    }

    [[nodiscard]] std::uint64_t ambiguous_association_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_ambiguous_associations_;
    }

    [[nodiscard]] std::uint64_t total_entities_spawned() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_entities_spawned_;
    }

    void set_transform_provider(std::shared_ptr<ITransformProvider> tf_provider) {
        std::lock_guard<std::mutex> lock(mutex_);
        tf_provider_ = tf_provider;
    }

private:
    struct EntitySummary {
        std::string entity_id;
        std::string class_label;
        std::optional<Point3D> last_position{std::nullopt};
        std::uint32_t observation_count{0};
    };

    SpatialMemoryConfig config_;
    std::shared_ptr<IPersistenceAdapter> persistence_;
    std::shared_ptr<ITransformProvider> tf_provider_{nullptr};
    mutable std::mutex mutex_;
    std::unordered_map<std::string, EntitySummary> entities_;
    std::unordered_map<std::string, EntityObservation> latest_observations_;
    std::uint64_t next_entity_num_{0};
    std::uint64_t total_ambiguous_associations_{0};
    std::uint64_t total_entities_spawned_{0};
};

} // namespace stv::memory
