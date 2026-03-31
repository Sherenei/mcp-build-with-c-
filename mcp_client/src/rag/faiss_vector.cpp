/**
 * @file vector_index_faiss.cpp
 * @brief VectorIndex FAISS版本实现
 */

#include "agent_rpc/mcp/rag/faiss_vector.h"
#include "agent_rpc/common/logger.h"

#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>

using json = nlohmann::json;

namespace agent_rpc {
namespace mcp {
namespace rag {

// ============================================================================
// 构造/析构
// ============================================================================

VectorIndex::VectorIndex(const IndexConfig& config)
    : config_(config) {
    
    buildIndex();
}

VectorIndex::~VectorIndex() = default;

VectorIndex::VectorIndex(VectorIndex&& other) noexcept
    : config_(std::move(other.config_))
    , version_(std::move(other.version_))
    , tools_(std::move(other.tools_))
    , id_to_name_(std::move(other.id_to_name_))
    , index_(std::move(other.index_))
    , ivf_index_(std::move(other.ivf_index_))
    , next_id_(other.next_id_) {
    // mutex 不能移动，需要重新初始化
}

VectorIndex& VectorIndex::operator=(VectorIndex&& other) noexcept {
    if (this != &other) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::lock_guard<std::mutex> other_lock(other.mutex_);
        
        config_ = std::move(other.config_);
        version_ = std::move(other.version_);
        tools_ = std::move(other.tools_);
        id_to_name_ = std::move(other.id_to_name_);
        index_ = std::move(other.index_);
        ivf_index_ = std::move(other.ivf_index_);
        next_id_ = other.next_id_;
    }
    return *this;
}

// ============================================================================
// 索引构建
// ============================================================================

void VectorIndex::buildIndex() {
    if (config_.metric == "IP") {
        // 内积（余弦相似度需要归一化）
        index_ = std::make_unique<faiss::IndexFlatIP>(config_.dimension);
    } else {
        // 默认使用L2距离
        index_ = std::make_unique<faiss::IndexFlatL2>(config_.dimension);
    }
    
    if (config_.type == IndexType::IVF_FLAT) {
        // 创建IVF索引
        auto quantizer = new faiss::IndexFlatL2(config_.dimension);
        ivf_index_ = std::make_unique<faiss::IndexIVFFlat>(
            quantizer, config_.dimension, config_.nlist, 
            config_.metric == "IP" ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
        ivf_index_->own_fields = true;  // 自动管理quantizer
        ivf_index_->nprobe = config_.nprobe;
        
        // 如果有数据，需要训练
        if (!tools_.empty()) {
            std::vector<float> all_embeddings;
            for (const auto& pair : tools_) {
                const auto& emb = pair.second.embedding;
                all_embeddings.insert(all_embeddings.end(), emb.begin(), emb.end());
            }
            
            ivf_index_->train(tools_.size(), all_embeddings.data());
            
            // 将数据添加到IVF索引
            for (const auto& pair : tools_) {
                const auto& tool = pair.second;
                ivf_index_->add(1, tool.embedding.data());
            }
        }
    }
}

void VectorIndex::rebuildIndexLocked() {
    if (tools_.empty()) {
        buildIndex();
        return;
    }
    
    // 收集所有向量
    std::vector<std::vector<float>> embeddings;
    embeddings.reserve(tools_.size());
    
    for (const auto& pair : tools_) {
        embeddings.push_back(pair.second.embedding);
    }
    
    // 重新构建索引
    buildIndex();
    
    // 重新添加所有工具
    if (config_.type == IndexType::IVF_FLAT && ivf_index_) {
        // IVF需要训练
        std::vector<float> all_data;
        all_data.reserve(embeddings.size() * config_.dimension);
        for (const auto& emb : embeddings) {
            all_data.insert(all_data.end(), emb.begin(), emb.end());
        }
        
        ivf_index_->train(embeddings.size(), all_data.data());
        
        for (size_t i = 0; i < embeddings.size(); ++i) {
            ivf_index_->add(1, embeddings[i].data());
        }
    } else {
        // Flat索引直接添加
        for (const auto& emb : embeddings) {
            index_->add(1, emb.data());
        }
    }
}

bool VectorIndex::validateEmbedding(const std::vector<float>& embedding) const {
    return !embedding.empty() && 
           static_cast<int>(embedding.size()) == config_.dimension;
}

faiss::idx_t VectorIndex::getNextId() {
    return next_id_++;
}

// ============================================================================
// 工具管理
// ============================================================================

void VectorIndex::addTool(const IndexedTool& tool) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!validateEmbedding(tool.embedding)) {
        throw std::runtime_error("Invalid embedding dimension");
    }
    
    // 检查是否已存在
    auto it = tools_.find(tool.name);
    if (it != tools_.end()) {
        // 已存在，更新
        updateTool(tool);
        return;
    }
    
    IndexedTool new_tool = tool;
    auto now = std::chrono::system_clock::now().time_since_epoch();
    new_tool.created_at = std::chrono::duration_cast<std::chrono::seconds>(now).count();
    new_tool.updated_at = new_tool.created_at;
    new_tool.faiss_id = getNextId();
    
    // 添加到FAISS索引
    if (ivf_index_ && config_.type == IndexType::IVF_FLAT) {
        // IVF索引需要先训练，这里假设已经训练过
        if (!ivf_index_->is_trained) {
            // 如果还没训练，先训练
            std::vector<float> all_data = tool.embedding; // 至少一个样本
            ivf_index_->train(1, all_data.data());
        }
        ivf_index_->add(1, tool.embedding.data());
    } else {
        index_->add(1, tool.embedding.data());
    }
    
    // 存储元数据
    tools_[tool.name] = new_tool;
    id_to_name_[new_tool.faiss_id] = tool.name;
    
    LOG_DEBUG("Added tool: " + tool.name + " with FAISS ID: " + 
              std::to_string(new_tool.faiss_id));
}

void VectorIndex::addTools(const std::vector<IndexedTool>& tools) {
    if (tools.empty()) return;
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::vector<IndexedTool> new_tools;
    std::vector<float> all_embeddings;
    std::vector<faiss::idx_t> all_ids;
    
    auto now = std::chrono::system_clock::now().time_since_epoch();
    int64_t timestamp = std::chrono::duration_cast<std::chrono::seconds>(now).count();
    
    for (auto tool : tools) {
        if (!validateEmbedding(tool.embedding)) {
            LOG_WARN("Skipping tool " + tool.name + " due to invalid embedding");
            continue;
        }
        
        // 检查是否已存在
        if (tools_.find(tool.name) != tools_.end()) {
            LOG_WARN("Tool " + tool.name + " already exists, skipping");
            continue;
        }
        
        tool.created_at = timestamp;
        tool.updated_at = timestamp;
        tool.faiss_id = getNextId();
        
        new_tools.push_back(tool);
        all_embeddings.insert(all_embeddings.end(), 
                             tool.embedding.begin(), 
                             tool.embedding.end());
        all_ids.push_back(tool.faiss_id);
    }
    
    if (new_tools.empty()) return;
    
    // 批量添加到FAISS
    if (ivf_index_ && config_.type == IndexType::IVF_FLAT) {
        if (!ivf_index_->is_trained) {
            ivf_index_->train(new_tools.size(), all_embeddings.data());
        }
        ivf_index_->add_with_ids(new_tools.size(), all_embeddings.data(), all_ids.data());
    } else {
        index_->add_with_ids(new_tools.size(), all_embeddings.data(), all_ids.data());
    }
    
    // 存储元数据
    for (const auto& tool : new_tools) {
        tools_[tool.name] = tool;
        id_to_name_[tool.faiss_id] = tool.name;
    }
    
    LOG_INFO("Added " + std::to_string(new_tools.size()) + " tools to index");
}

bool VectorIndex::removeTool(const std::string& tool_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = tools_.find(tool_name);
    if (it == tools_.end()) {
        return false;
    }
    
    faiss::idx_t faiss_id = it->second.faiss_id;
    
    // 从FAISS移除（FAISS不支持直接移除，需要重建索引）
    // 这里我们简单地从map中移除，并在需要时重建索引
    // 对于生产环境，可能需要更复杂的标记删除机制
    
    id_to_name_.erase(faiss_id);
    tools_.erase(it);
    
    // 标记需要重建索引
    // 简单实现：下次搜索或添加时重建
    
    LOG_DEBUG("Removed tool: " + tool_name + " with FAISS ID: " + 
              std::to_string(faiss_id));
    return true;
}

bool VectorIndex::updateTool(const IndexedTool& tool) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = tools_.find(tool.name);
    if (it == tools_.end()) {
        return false;
    }
    
    if (!validateEmbedding(tool.embedding)) {
        throw std::runtime_error("Invalid embedding dimension");
    }
    
    IndexedTool updated_tool = tool;
    updated_tool.created_at = it->second.created_at;
    updated_tool.faiss_id = it->second.faiss_id;
    
    auto now = std::chrono::system_clock::now().time_since_epoch();
    updated_tool.updated_at = std::chrono::duration_cast<std::chrono::seconds>(now).count();
    
    // 更新向量（需要重建索引或标记更新）
    // 简单实现：先移除再添加
    // 生产环境可以考虑使用支持更新的索引
    
    // 先移除旧的FAISS ID记录
    id_to_name_.erase(updated_tool.faiss_id);
    
    // 更新工具
    it->second = updated_tool;
    
    // 重新添加到索引（需要重建）
    // 这里我们简单地在下次搜索时重建
    
    LOG_DEBUG("Updated tool: " + tool.name);
    return true;
}

const IndexedTool* VectorIndex::getTool(const std::string& tool_name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = tools_.find(tool_name);
    if (it == tools_.end()) {
        return nullptr;
    }
    return &it->second;
}

bool VectorIndex::hasTool(const std::string& tool_name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tools_.find(tool_name) != tools_.end();
}

std::vector<IndexedTool> VectorIndex::getAllTools() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::vector<IndexedTool> result;
    result.reserve(tools_.size());
    for (const auto& pair : tools_) {
        result.push_back(pair.second);
    }
    return result;
}

// ============================================================================
// 搜索
// ============================================================================

std::vector<SearchResult> VectorIndex::search(
    const std::vector<float>& query_embedding,
    int top_k,
    float threshold,
    bool use_similarity) const {
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (tools_.empty() || !validateEmbedding(query_embedding)) {
        return {};
    }
    
    // 确保top_k不超过索引大小
    top_k = std::min(top_k, static_cast<int>(tools_.size()));
    if (top_k <= 0) return {};
    
    // 准备搜索结果存储
    std::vector<faiss::idx_t> labels(top_k);
    std::vector<float> distances(top_k);
    
    // 执行搜索
    if (ivf_index_ && config_.type == IndexType::IVF_FLAT) {
        // IVF索引可能因为删除操作而需要重建
        if (ivf_index_->ntotal != static_cast<int64_t>(tools_.size())) {
            // 数据不一致，需要重建索引
            const_cast<VectorIndex*>(this)->rebuildIndexLocked();
        }
        ivf_index_->search(1, query_embedding.data(), top_k, 
                          distances.data(), labels.data());
    } else {
        if (index_->ntotal != static_cast<int64_t>(tools_.size())) {
            const_cast<VectorIndex*>(this)->rebuildIndexLocked();
        }
        index_->search(1, query_embedding.data(), top_k, 
                      distances.data(), labels.data());
    }
    
    // 转换为结果
    std::vector<SearchResult> results;
    float max_distance = 0.0f;
    
    for (int i = 0; i < top_k; ++i) {
        if (labels[i] < 0) continue;
        
        auto it = id_to_name_.find(labels[i]);
        if (it == id_to_name_.end()) continue;
        
        auto tool_it = tools_.find(it->second);
        if (tool_it == tools_.end()) continue;
        
        SearchResult result;
        result.tool = tool_it->second;
        result.distance = distances[i];
        
        if (config_.metric == "IP") {
            // 内积距离，需要转换为相似度
            // 如果向量已归一化，内积就是余弦相似度
            result.similarity = distances[i];
        } else {
            // L2距离转相似度
            result.similarity = l2ToSimilarity(distances[i]);
            max_distance = std::max(max_distance, distances[i]);
        }
        
        results.push_back(result);
    }
    
    // 按距离/相似度排序并过滤
    if (config_.metric == "IP") {
        // 内积：值越大越相似
        std::sort(results.begin(), results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.distance > b.distance;
            });
        
        if (use_similarity) {
            results.erase(
                std::remove_if(results.begin(), results.end(),
                    [threshold](const SearchResult& r) {
                        return r.similarity < threshold;
                    }),
                results.end());
        } else {
            // 对于内积，距离阈值需要反向处理
            float distance_threshold = threshold;
            results.erase(
                std::remove_if(results.begin(), results.end(),
                    [distance_threshold](const SearchResult& r) {
                        return r.distance < distance_threshold;
                    }),
                results.end());
        }
    } else {
        // L2：值越小越相似
        std::sort(results.begin(), results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.distance < b.distance;
            });
        
        if (use_similarity) {
            results.erase(
                std::remove_if(results.begin(), results.end(),
                    [threshold](const SearchResult& r) {
                        return r.similarity < threshold;
                    }),
                results.end());
        } else {
            results.erase(
                std::remove_if(results.begin(), results.end(),
                    [threshold](const SearchResult& r) {
                        return r.distance > threshold;
                    }),
                results.end());
        }
    }
    
    // 确保不超过top_k
    if (static_cast<int>(results.size()) > top_k) {
        results.resize(top_k);
    }
    
    // 如果没有结果，返回空
    if (results.empty() && !tools_.empty()) {
        // 可以返回最佳匹配
        if (!results.empty()) {
            results.push_back(results[0]);
        }
    }
    
    return results;
}

float VectorIndex::cosineSimilarity(
    const std::vector<float>& a,
    const std::vector<float>& b) {
    
    if (a.size() != b.size() || a.empty()) {
        return 0.0f;
    }
    
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    
    for (size_t i = 0; i < a.size(); ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

float VectorIndex::l2ToSimilarity(float l2_distance, float max_distance) {
    // 将L2距离转换为[0,1]范围的相似度
    // similarity = 1 / (1 + distance)
    return 1.0f / (1.0f + l2_distance);
}

// ============================================================================
// 持久化
// ============================================================================

bool VectorIndex::saveToFile(const std::string& base_path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    try {
        // 保存FAISS索引
        std::string index_path = base_path + ".faiss";
        if (ivf_index_ && config_.type == IndexType::IVF_FLAT) {
            faiss::write_index(ivf_index_.get(), index_path.c_str());
        } else {
            faiss::write_index(index_.get(), index_path.c_str());
        }
        
        // 保存元数据
        std::string meta_path = base_path + ".json";
        
        json tools_array = json::array();
        
        for (const auto& pair : tools_) {
            const IndexedTool& tool = pair.second;
            
            json tool_json = {
                {"name", tool.name},
                {"description", tool.description},
                {"input_schema", tool.input_schema},
                {"embedding", tool.embedding},
                {"created_at", tool.created_at},
                {"updated_at", tool.updated_at},
                {"faiss_id", tool.faiss_id}
            };
            
            tools_array.push_back(tool_json);
        }
        
        json meta_json = {
            {"version", version_},
            {"config", {
                {"type", config_.type == IndexType::FLAT ? "FLAT" : "IVF_FLAT"},
                {"dimension", config_.dimension},
                {"nlist", config_.nlist},
                {"nprobe", config_.nprobe},
                {"metric", config_.metric}
            }},
            {"next_id", next_id_},
            {"tools", tools_array}
        };
        
        std::ofstream file(meta_path);
        if (!file.is_open()) {
            LOG_ERROR("Failed to open metadata file for writing: " + meta_path);
            return false;
        }
        
        file << meta_json.dump(2);
        file.close();
        
        LOG_INFO("Saved vector index to: " + base_path + ".* (" + 
                std::to_string(tools_.size()) + " tools)");
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to save vector index: " + std::string(e.what()));
        return false;
    }
}

bool VectorIndex::loadFromFile(const std::string& base_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    try {
        // 加载元数据
        std::string meta_path = base_path + ".json";
        std::ifstream file(meta_path);
        if (!file.is_open()) {
            LOG_WARN("Metadata file not found: " + meta_path);
            return false;
        }
        
        json meta_json = json::parse(file);
        file.close();
        
        // 读取版本
        if (meta_json.contains("version")) {
            version_ = meta_json["version"].get<std::string>();
        }
        
        // 读取配置
        if (meta_json.contains("config")) {
            auto config_json = meta_json["config"];
            std::string type_str = config_json.value("type", "FLAT");
            config_.type = (type_str == "FLAT") ? IndexType::FLAT : IndexType::IVF_FLAT;
            config_.dimension = config_json.value("dimension", 1536);
            config_.nlist = config_json.value("nlist", 100);
            config_.nprobe = config_json.value("nprobe", 10);
            config_.metric = config_json.value("metric", "L2");
        }
        
        // 读取next_id
        next_id_ = meta_json.value("next_id", 0);
        
        // 清空现有数据
        tools_.clear();
        id_to_name_.clear();
        
        // 加载工具
        if (meta_json.contains("tools")) {
            for (const auto& tool_json : meta_json["tools"]) {
                IndexedTool tool;
                tool.name = tool_json.value("name", "");
                tool.description = tool_json.value("description", "");
                tool.input_schema = tool_json.value("input_schema", "");
                tool.created_at = tool_json.value("created_at", 0);
                tool.updated_at = tool_json.value("updated_at", 0);
                tool.faiss_id = tool_json.value("faiss_id", -1);
                
                if (tool_json.contains("embedding")) {
                    for (const auto& val : tool_json["embedding"]) {
                        tool.embedding.push_back(val.get<float>());
                    }
                }
                
                if (!tool.name.empty() && tool.faiss_id >= 0) {
                    tools_[tool.name] = tool;
                    id_to_name_[tool.faiss_id] = tool.name;
                }
            }
        }
        
        // 加载FAISS索引
        std::string index_path = base_path + ".faiss";
        std::unique_ptr<faiss::Index> loaded_index(
            faiss::read_index(index_path.c_str()));
        
        if (config_.type == IndexType::IVF_FLAT) {
            ivf_index_.reset(dynamic_cast<faiss::IndexIVFFlat*>(loaded_index.release()));
            if (!ivf_index_) {
                throw std::runtime_error("Failed to load IVF index");
            }
            ivf_index_->nprobe = config_.nprobe;
        } else {
            index_ = std::move(loaded_index);
        }
        
        LOG_INFO("Loaded vector index from: " + base_path + ".* (" + 
                std::to_string(tools_.size()) + " tools)");
        return true;
        
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to load vector index: " + std::string(e.what()));
        return false;
    }
}

// ============================================================================
// 状态管理
// ============================================================================

size_t VectorIndex::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tools_.size();
}

void VectorIndex::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    tools_.clear();
    id_to_name_.clear();
    buildIndex();  // 重建空索引
    next_id_ = 0;
}

bool VectorIndex::rebuildIndex(const IndexConfig& new_config) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    config_ = new_config;
    rebuildIndexLocked();
    
    return true;
}

} // namespace rag
} // namespace mcp
} // namespace agent_rpc