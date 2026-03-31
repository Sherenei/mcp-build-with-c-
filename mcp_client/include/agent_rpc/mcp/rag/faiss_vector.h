/**
 * @file vector_index_faiss.h
 * @brief 基于 FAISS 的内存向量索引，支持快速相似度搜索
 * 
 * Requirements: 1.3, 1.4, 3.1, 3.2, 3.3, 3.4
 * Task 5: 实现 VectorIndex (FAISS版本)
 */

#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <cstdint>
#include <memory>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>

namespace agent_rpc {
namespace mcp {
namespace rag {

/**
 * @brief 索引类型
 */
enum class IndexType {
    FLAT,           ///< 暴力搜索，最精确但速度慢
    IVF_FLAT,       ///< 倒排索引，速度快但精度略有损失
};

/**
 * @brief 索引配置
 */
struct IndexConfig {
    IndexType type = IndexType::FLAT;
    int dimension = 1536;           ///< 向量维度
    int nlist = 100;                ///< IVF索引的聚类中心数
    int nprobe = 10;                ///< IVF搜索时要探查的聚类数
    std::string metric = "L2";      ///< 距离度量: "L2" 或 "IP" (内积)
};

/**
 * @brief 索引中的工具记录
 */
struct IndexedTool {
    std::string name;                 ///< 工具名称
    std::string description;          ///< 工具描述
    std::string input_schema;         ///< 输入参数 JSON Schema
    std::vector<float> embedding;     ///< 向量表示
    int64_t created_at = 0;           ///< 创建时间戳
    int64_t updated_at = 0;           ///< 更新时间戳
    faiss::idx_t faiss_id = -1;       ///< FAISS中的ID
};

/**
 * @brief 搜索结果
 */
struct SearchResult {
    IndexedTool tool;                 ///< 工具信息
    float distance;                   ///< 距离/L2距离
    float similarity;                 ///< 相似度分数 [0, 1] (仅用于内积)
};

/**
 * @brief 基于FAISS的向量索引类
 * 
 * 支持：
 * - 工具的增删改查
 * - 基于FAISS的高效相似度搜索
 * - 持久化到文件
 * - 线程安全
 */
class VectorIndex {
public:
    /**
     * @brief 构造函数
     * @param config 索引配置
     */
    explicit VectorIndex(const IndexConfig& config = IndexConfig{});
    
    ~VectorIndex();
    
    // 禁止拷贝
    VectorIndex(const VectorIndex&) = delete;
    VectorIndex& operator=(const VectorIndex&) = delete;
    
    // 允许移动
    VectorIndex(VectorIndex&& other) noexcept;
    VectorIndex& operator=(VectorIndex&& other) noexcept;
    
    // ========================================================================
    // 工具管理
    // ========================================================================
    
    /**
     * @brief 添加工具到索引
     * @param tool 工具信息（必须包含 embedding）
     */
    void addTool(const IndexedTool& tool);
    
    /**
     * @brief 批量添加工具
     * @param tools 工具列表
     */
    void addTools(const std::vector<IndexedTool>& tools);
    
    /**
     * @brief 从索引移除工具
     * @param tool_name 工具名称
     * @return 如果工具存在并被移除返回 true
     */
    bool removeTool(const std::string& tool_name);
    
    /**
     * @brief 更新工具信息
     * @param tool 新的工具信息
     * @return 如果工具存在并被更新返回 true
     */
    bool updateTool(const IndexedTool& tool);
    
    /**
     * @brief 获取工具信息
     * @param tool_name 工具名称
     * @return 工具信息，如果不存在返回 nullptr
     */
    const IndexedTool* getTool(const std::string& tool_name) const;
    
    /**
     * @brief 检查工具是否存在
     */
    bool hasTool(const std::string& tool_name) const;
    
    /**
     * @brief 获取所有工具
     */
    std::vector<IndexedTool> getAllTools() const;
    
    // ========================================================================
    // 搜索
    // ========================================================================
    
    /**
     * @brief 搜索最相似的 K 个工具
     * @param query_embedding 查询向量
     * @param top_k 返回数量
     * @param threshold 相似度阈值 (0-1) 或距离阈值
     * @param use_similarity 是否使用相似度而非距离进行过滤
     * @return 搜索结果，按距离/相似度排序
     */
    std::vector<SearchResult> search(
        const std::vector<float>& query_embedding,
        int top_k,
        float threshold = 0.0f,
        bool use_similarity = false) const;
    
    /**
     * @brief 计算余弦相似度
     */
    static float cosineSimilarity(
        const std::vector<float>& a,
        const std::vector<float>& b);
    
    /**
     * @brief L2距离转相似度
     */
    static float l2ToSimilarity(float l2_distance, float max_distance = 10.0f);
    
    // ========================================================================
    // 持久化
    // ========================================================================
    
    /**
     * @brief 保存索引到文件
     * @param base_path 基础文件路径（会自动添加后缀）
     * @return 如果保存成功返回 true
     */
    bool saveToFile(const std::string& base_path) const;
    
    /**
     * @brief 从文件加载索引
     * @param base_path 基础文件路径（会自动添加后缀）
     * @return 如果加载成功返回 true
     */
    bool loadFromFile(const std::string& base_path);
    
    // ========================================================================
    // 状态和配置
    // ========================================================================
    
    /**
     * @brief 获取索引大小
     */
    size_t size() const;
    
    /**
     * @brief 清空索引
     */
    void clear();
    
    /**
     * @brief 获取索引版本
     */
    std::string getVersion() const { return version_; }
    
    /**
     * @brief 设置索引版本
     */
    void setVersion(const std::string& version) { version_ = version; }
    
    /**
     * @brief 获取配置
     */
    IndexConfig getConfig() const { return config_; }
    
    /**
     * @brief 重建索引（当需要更改配置时）
     */
    bool rebuildIndex(const IndexConfig& new_config);

private:
    // 内部辅助函数
    void buildIndex();
    void rebuildIndexLocked();
    faiss::idx_t getNextId();

    //由于这里的删除索引操作只是简单地从工具列表中删除，修改时再重建索引，如果需要标记删除的话可以实现这些函数
    void updateFaissIndex(faiss::idx_t id, const std::vector<float>& embedding);
    void removeFromFaiss(faiss::idx_t id);
    
    // 将工具转换为FAISS向量格式
    std::vector<float> toolToVector(const IndexedTool& tool) const;
    
    // 检查向量维度
    bool validateEmbedding(const std::vector<float>& embedding) const;

private:
    IndexConfig config_;
    std::string version_ = "1.0-faiss";
    
    // 数据存储
    std::unordered_map<std::string, IndexedTool> tools_;  // name -> tool
    std::unordered_map<faiss::idx_t, std::string> id_to_name_;  // faiss_id -> name
    mutable std::mutex mutex_;
    
    // FAISS索引
    std::unique_ptr<faiss::Index> index_;
    faiss::idx_t next_id_ = 0;
    
    // 用于IVF索引的参数
    std::unique_ptr<faiss::IndexIVFFlat> ivf_index_;
};

} // namespace rag
} // namespace mcp
} // namespace agent_rpc