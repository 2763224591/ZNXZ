from typing import List, Dict, Union,Any
from collections import defaultdict, Counter # 确保导入 Counter
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
# 数据库管理类
from DatabaseManager import DatabaseManager
# 数据处理类
from DataProcessor import DataProcessorFactory
# 图转换器
from GraphTransformer import GraphTransformer
# 社区提取
from extract_community import ExtractCommunity # 新增此行
import hashlib
# ================================
# 7. 知识库管理类
# ================================
GRAPH_FIELD_SEP = "<SEP>"
class KnowledgeBaseManager:
    """知识库管理类，负责文件处理、图谱构建和社区发现的协调。"""

    def __init__(self, db_manager: DatabaseManager, llm_api):
        """
        初始化 KnowledgeBaseManager。

        Args:
            db_manager (DatabaseManager): 数据库管理实例。
            llm_api: LLM API 实例，用于调用大语言模型。
        """
        self.db_manager = db_manager
        self.data_factory = DataProcessorFactory()
        self.graph_transformer = GraphTransformer(llm_api)
        self.extract_community = ExtractCommunity(db_manager, llm_api)
        self.llm_api=llm_api

    async def process_file_async(self, file_path: str) -> Union[bool, List[GraphDocument]]:
        """
        异步处理单个文件，包括加载、分块、图转换和社区聚类。

        Args:
            file_path (str): 要处理的文件路径。

        Returns:
            bool: 处理成功返回 True，否则返回 False。
        """
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return False

        processor = self.data_factory.get_processor(file_path)
        if not processor:
            print(f"不支持的文件类型: {file_path}")
            return False

        try:
            file_hash = processor.get_file_hash(file_path)

            if self.db_manager.check_file_exists(file_path, file_hash):
                print(f"文件未变更，跳过: {file_path}")
                return True

            print(f"处理文件: {file_path}")

            # 删除旧数据
            self.db_manager.remove_old_file_data(file_path)

            # 加载并分块文档
            documents = processor.load_documents(file_path)
            print(f"加载文件: {file_path}成功")

            # 为文档块设置元数据，特别是 chunk_id (用于后续数据库操作)
            for doc in documents:
                # 使用与 GraphDocument 创建和摘要存储相同的 ID 生成逻辑
                # 这通常意味着使用内容的哈希值
                chunk_id = _compute_content_hash(doc.page_content, prefix="chunk-") # 新的
                doc.metadata["source"] = file_path
                doc.metadata["chunk_id"] = chunk_id  # <-- 使用哈希 ID 作为 chunk_id

            # 图文档转换 -> 提取实体/关系及 embedding
            graph_documents = await self.graph_transformer.convert_to_graph_documents(documents)
            # self.db_manager.graph.add_graph_documents(
            #     graph_documents, baseEntityLabel=True, include_source=True
            # )

            # 更新文件记录
            self.db_manager.add_file_record(file_path, processor.get_file_hash(file_path))

            print(f"文件 {file_path} 处理完成，生成 {len(graph_documents)} 个 GraphDocument。")
            return graph_documents

        except Exception as e:
            print(f"处理文件失败 {file_path}: {e}")
            import traceback
            traceback.print_exc()  # 打印详细错误堆栈
            return False

    async def process_directory(self, directory_path: str) -> Dict[str, Union[bool, List[GraphDocument]]]:
        """
        异步处理目录中的所有文件。

        Args:
            directory_path (str): 要处理的目录路径。

        Returns:
            Dict[str, Union[bool, List[GraphDocument]]]:
                以文件路径为键，处理结果 (bool 或 GraphDocument 列表) 为值的字典。
        """
        results = {} # 存储每个文件的处理结果

        if not os.path.exists(directory_path):
            print(f"目录不存在: {directory_path}")
            return results

        tasks = []
        file_paths = []

        for root, dirs, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                file_paths.append(file_path)
                tasks.append(self.process_file_async(file_path))

        task_results = await asyncio.gather(*tasks)

        # 将结果与文件路径对应起来
        for file_path, res in zip(file_paths, task_results):
            # res 现在是 List[GraphDocument] 或 False
            results[file_path] = res

        return results

    async def update_knowledge_base(self, paths: List[str]) -> Dict[str, Union[bool, Dict[str, Union[bool, List[GraphDocument]]], List[GraphDocument]]]:
        """
        异步更新知识库，处理给定的文件或目录路径。

        Args:
            paths (List[str]): 文件或目录路径列表。

        Returns:
           Dict[str, Union[bool, Dict, List[GraphDocument]]]: 处理结果字典。
              键是路径，值是该路径（文件或目录）的处理结果。
              如果是目录，值是一个字典 (来自 process_directory)。
              如果是文件，值是 GraphDocument 列表或 False。
        """
        results = {}
        tasks = []
        paths_to_flatten = []

        for path in paths:
            if os.path.isfile(path):
                tasks.append(self.process_file_async(path))
                paths_to_flatten.append(path) # 标记这是单个文件
            elif os.path.isdir(path):
                tasks.append(self.process_directory(path))
                paths_to_flatten.append(path) # 标记这是目录
            else:
                print(f"路径不存在: {path}")
                results[path] = False

        task_results = await asyncio.gather(*tasks)

        # 处理 gather 的结果，区分文件和目录
        for path, res in zip(paths_to_flatten, task_results):
            if os.path.isdir(path):
                # 如果是目录，res 是 process_directory 返回的字典 {file_path: result}
                results[path] = res # 将整个目录的结果字典存入
            else:
                # 如果是文件，res 是 process_file_async 返回的 GraphDocument 列表或 False
                results[path] = {path: res}

        return results

    async def check_and_remove_deleted_files(self) -> List[str]:
        """
        检查并移除数据库中已记录但实际已被删除的文件数据。

        Returns:
            List[str]: 已删除的文件路径列表。
        """
        try:
            recorded_files = self.db_manager.get_all_file_records()
            deleted_files = []
            for file_path in recorded_files:
                if not os.path.exists(file_path):
                    print(f"检测到已删除文件: {file_path}")
                    deleted_files.append(file_path)
                    self.db_manager.remove_file_record(file_path)

            if deleted_files:
                print(f"共清理了 {len(deleted_files)} 个已删除文件的数据")
            return deleted_files

        except Exception as e:
            print(f"检查删除文件时出错: {e}")
            return []

    def _extract_graph_documents_from_results(self, processed_results: Dict[str, Any]) -> List[GraphDocument]:
        """
        从 update_knowledge_base 的返回结果中递归提取所有 GraphDocument 对象。

        Args:
            processed_results (Dict[str, Any]):
                update_knowledge_base 的返回结果。
                其结构为 {path: {file_path: result}}，其中 path 可以是文件或目录路径，
                result 是 List[GraphDocument] 或 False。

        Returns:
            List[GraphDocument]: 提取出的 GraphDocument 对象列表。
        """
        all_graph_documents = []
        # 遍历最外层的字典 (键是传给 update_knowledge_base 的路径)
        for path_key, inner_dict_or_result in processed_results.items():
            if isinstance(inner_dict_or_result, dict):
                # inner_dict_or_result 是 {file_path: result} 这种结构
                # 遍历内层字典 (键是具体的文件路径)
                for file_path, result in inner_dict_or_result.items():
                    if isinstance(result, list):
                        # 检查列表是否包含 GraphDocument 对象
                        if result and isinstance(result[0], GraphDocument):
                            all_graph_documents.extend(result)
                    # elif result == False:
                    #     # 处理失败或跳过的文件，忽略
                    #     pass
                    # 可以根据需要添加对其他类型的处理
            # else:
            #     # 根据新的设计，processed_results 的 value 应该总是 dict
            #     # 如果出现其他情况，可以选择记录日志或忽略
            #     pass
        return all_graph_documents

    async def _merge_and_upsert_graph_data(self, graph_documents: List[GraphDocument]):
        """
        合并来自所有 GraphDocument 的节点和关系，然后将最终结果存入数据库。
        模仿 nano-GraphRAG 的 _merge_nodes_then_upsert 和 _merge_edges_then_upsert 逻辑。
        """
        if not graph_documents:
            print("没有 GraphDocument 需要合并。")
            return

        print(f"开始合并 {len(graph_documents)} 个 GraphDocument...")

        # 1. 聚合阶段
        # 使用 defaultdict(list) 来聚合同名的节点和同源-目标的关系
        aggregated_nodes = defaultdict(list)  # key: entity_name (Node.id), value: List[Node]
        aggregated_edges = defaultdict(list)  # key: (src_id, tgt_id), value: List[Relationship]

        for graph_doc in graph_documents:
            for node in graph_doc.nodes:
                # 使用 Node.id 作为实体的唯一标识符进行聚合
                aggregated_nodes[node.id].append(node)

            for rel in graph_doc.relationships:
                # 使用源和目标节点的 id 作为关系的唯一标识符进行聚合
                # 注意：如果图是无向的，且需要统一顺序，可以使用 tuple(sorted([rel.source.id, rel.target.id]))
                # 但通常在知识图谱中关系是有方向的，这里我们保持原始顺序
                edge_key = (rel.source.id, rel.target.id)
                aggregated_edges[edge_key].append(rel)

        print(f"聚合完成: {len(aggregated_nodes)} 个唯一实体, {len(aggregated_edges)} 个唯一关系。")

        # 2. 合并与入库阶段 (实体)
        print("开始合并并入库实体...")
        merge_node_tasks = []
        for entity_name, node_list in aggregated_nodes.items():
            # 为每个实体创建一个合并任务
            task = self._merge_single_node(entity_name, node_list)
            merge_node_tasks.append(task)

        # 并发执行实体合并与入库 (可以控制并发数)
        node_results = await asyncio.gather(*merge_node_tasks, return_exceptions=True)
        successful_nodes = sum(1 for r in node_results if not isinstance(r, Exception))
        print(f"实体合并与入库完成。成功处理 {successful_nodes}/{len(merge_node_tasks)} 个实体。")

        # 3. 合并与入库阶段 (关系)
        print("开始合并并入库关系...")
        merge_edge_tasks = []
        for (src_id, tgt_id), edge_list in aggregated_edges.items():
            # 为每个关系创建一个合并任务
            task = self._merge_single_edge(src_id, tgt_id, edge_list)
            merge_edge_tasks.append(task)

        # 并发执行关系合并与入库 (可以控制并发数)
        edge_results = await asyncio.gather(*merge_edge_tasks, return_exceptions=True)
        successful_edges = sum(1 for r in edge_results if not isinstance(r, Exception))
        print(f"关系合并与入库完成。成功处理 {successful_edges}/{len(merge_edge_tasks)} 个关系。")

    async def _merge_single_node(self, entity_name: str, node_list: List[Node]):
        """合并单个实体的所有 Node 对象并存入数据库"""
        try:
            # --- 合并属性 ---
            descriptions = []
            sources = []  # 存储 chunk_id
            types = []

            for node in node_list:
                descriptions.append(node.properties.get("description", ""))
                # 假设 sources 是一个列表，存储 chunk_id
                sources.extend(node.properties.get("sources", []))
                types.append(node.type)

            # 去重
            unique_descriptions = list(set(filter(None, descriptions)))  # 过滤空描述
            unique_sources = list(set(filter(None, sources)))  # 过滤空 source
            # 类型投票 (选择最常见的类型)
            type_counter = Counter(types)
            final_type = type_counter.most_common(1)[0][0] if type_counter else "UNKNOWN"

            # 连接描述和来源 (使用 GRAPH_FIELD_SEP)
            merged_description = GRAPH_FIELD_SEP.join(sorted(unique_descriptions)) if unique_descriptions else ""
            merged_sources = GRAPH_FIELD_SEP.join(sorted(unique_sources)) if unique_sources else ""

            # --- 调用 LLM 优化（摘要）描述 ---
            if merged_description:
                merged_description = await self._handle_entity_relation_summary(
                    entity_name, merged_description, max_length=500
                )

            # --- 新增：基于合并后的最终描述生成 Embedding ---
            final_embedding = None
            if merged_description:  # 只有在有描述时才生成 embedding
                try:
                    # 使用合并后的描述生成最终的 embedding
                    # 也可以考虑使用 entity_name + merged_description
                    final_embedding = await self.db_manager.embeddings.embed_one_async(merged_description)
                    print(f"    -> 为实体 '{entity_name}' 生成了 embedding。")
                except Exception as e:
                    print(f"    -> 为实体 '{entity_name}' 生成 embedding 时出错: {e}。将不存储 embedding。")
                    # final_embedding 保持为 None
            upsert_node_query = """
            MERGE (n:__Entity__ {id: $entity_name})
            SET n.entity_type = $entity_type,
                n.description = $description,
                n.sources = $sources
            """
            # 只有在成功生成 embedding 时才设置它
            parameters = {
                "entity_name": entity_name,
                "entity_type": final_type,
                "description": merged_description,
                "sources": merged_sources,
                "embedding": final_embedding # 先注释掉，测试驱动是否支持
            }
            if final_embedding is not None:
                upsert_node_query += ",\n    n.embedding = $embedding"
                parameters["embedding"] = final_embedding  # 直接传递 list
            # 确保 SET 子句正确结束
            upsert_node_query += "\n"

            self.db_manager.graph.query(upsert_node_query, parameters)
            print(f"  成功合并并入库实体: {entity_name}")

        except Exception as e:
            print(f"  合并/入库实体 '{entity_name}' 时出错: {e}")
            # 可以选择记录日志
            raise  # 重新抛出以便 gather 捕获

    async def _merge_single_edge(self, src_id: str, tgt_id: str, edge_list: List[Relationship]):
        """合并单个关系的所有 Relationship 对象并存入数据库"""
        try:
            descriptions = []
            sources = []
            strengths = []  # 修改：使用 strengths 而非 weights

            for edge in edge_list:
                descriptions.append(edge.properties.get("description", ""))
                sources.extend(edge.properties.get("sources", []))
                try:
                    # 修改：获取并累加 strength
                    strengths.append(float(edge.properties.get("strength", 1.0)))
                except (ValueError, TypeError):
                    strengths.append(1.0)

            unique_descriptions = list(set(filter(None, descriptions)))
            unique_sources = list(set(filter(None, sources)))
            # 修改：累加 strength
            total_strength = sum(strengths)

            merged_description = GRAPH_FIELD_SEP.join(sorted(unique_descriptions)) if unique_descriptions else ""
            merged_sources = GRAPH_FIELD_SEP.join(sorted(unique_sources)) if unique_sources else ""

            # --- 调用 LLM 优化（摘要）描述 ---
            if merged_description:
                merged_description = await self._handle_entity_relation_summary(
                    (src_id, tgt_id), merged_description, max_length=400
                )

            # --- 新增：基于合并后的最终描述生成 Embedding ---
            final_embedding = None
            if merged_description:
                try:
                    final_embedding = await self.db_manager.embeddings.embed_one_async(merged_description)
                except Exception as e:
                    print(f"    -> 为关系 '{src_id} -> {tgt_id}' 生成 embedding 时出错: {e}。将不存储 embedding。")
            # --- 确保源和目标节点存在 ---
            # 如果节点不存在，Neo4j MERGE 会创建带有默认属性的节点
            # 或者可以先检查并创建占位符节点 (类似 nano-GraphRAG)
            # 这里依赖 MERGE 的行为

            # --- 入库 ---
            # 修改：在 Cypher 查询中使用 strength
            upsert_edge_query = """
            MERGE (s:__Entity__ {id: $src_id})
            MERGE (t:__Entity__ {id: $tgt_id})
            MERGE (s)-[r:RELATION]->(t)
            SET r.description = $description,
                r.sources = $sources,
                r.strength = $strength
            """
            # 修改：在参数中使用 total_strength
            parameters = {
                "src_id": src_id,
                "tgt_id": tgt_id,
                "description": merged_description,
                "sources": merged_sources,
                "strength": total_strength,  # 修改：传递 total_strength
                # "embedding": final_embedding
            }

            # --- 新增：有条件地添加 embedding 到 SET 子句和参数中 ---
            if final_embedding is not None:
                upsert_edge_query += ",\n    r.embedding = $embedding"
                parameters["embedding"] = final_embedding
                # --- 新增结束 ---

            # 确保 SET 子句正确结束
            upsert_edge_query += "\n"

            self.db_manager.graph.query(upsert_edge_query, parameters)

        except Exception as e:
            print(f"  合并/入库关系 '{src_id} -> {tgt_id}' 时出错: {e}")
            raise
    async def sync_knowledge_base(self, paths: List[str]) -> Dict[str, any]:
        """
        异步同步知识库，包括处理新文件、清理旧文件和执行后处理（如摘要生成）。

        Args:
            paths (List[str]): 要同步的文件或目录路径列表。

        Returns:
            Dict[str, any]: 同步结果摘要。
        """
        sync_results = {
            'processed_files': 0,
            'deleted_files': [],
            'total_processed': 0,
            'errors': []
        }

        try:
            print("=== 开始清理已删除文件 ===")
            deleted_files = await self.check_and_remove_deleted_files()
            sync_results['deleted_files'] = deleted_files

            print("=== 开始处理文件 ===")
            # processed_results 现在包含 GraphDocument 列表或 False
            processed_results = await self.update_knowledge_base(paths)
            # sync_results['processed_files'] = processed_results # 这个赋值不再适用
            # 需要重新计算实际处理成功的文件数（即返回了 GraphDocument 列表的数量）

            # --- 新增：提取所有 GraphDocument ---
            all_graph_documents = self._extract_graph_documents_from_results(processed_results)

            # 简单计算处理成功的文件数（基于返回了 GraphDocument 列表的项）
            # 注意：这假设 update_knowledge_base 中每个成功处理的文件返回一个 GraphDocument 列表
            # 如果一个文件产生 0 个 GraphDocument，它也算作处理了。
            # 更精确的计数可能需要在 process_file_async 中返回更多信息。
            successful_file_count = sum(
                1 for res in processed_results.values()
                if isinstance(res, list) and res and isinstance(res[0], GraphDocument)
            )
            # 也要检查目录返回的结果
            for res in processed_results.values():
                if isinstance(res, dict):  # 来自目录
                    successful_file_count += sum(
                        1 for file_res in res.values()
                        if isinstance(file_res, list) and file_res and isinstance(file_res[0], GraphDocument)
                    )

            sync_results['total_processed'] = successful_file_count
            print(f"总共处理了 {successful_file_count} 个文件，生成了 {len(all_graph_documents)} 个 GraphDocument。")
            # --- 新增结束 ---

            # --- 新增：合并与入库 ---
            if sync_results['total_processed'] > 0 and all_graph_documents:
                print("=== 开始合并图数据 ===")
                try:
                    await self._merge_and_upsert_graph_data(all_graph_documents)  # 调用新方法
                    print("=== 图数据合并与入库完成 ===")
                except Exception as e:
                    error_msg = f"图数据合并与入库阶段出错: {e}"
                    print(error_msg)
                    sync_results['errors'].append(error_msg)
                    raise
            # --- 修改：基于已合并的、完整数据进行后续步骤 ---
            # 只有在图数据成功合并后，才进行社区发现和摘要生成
            if sync_results['total_processed'] > 0 and not sync_results['errors']:
                print("=== 开始基于图的社区发现 ===")
                try:
                    # 调用新的基于图的社区发现方法
                    self.extract_community.perform_graph_based_clustering()
                except Exception as e:
                    error_msg = f"社区发现阶段出错: {e}"
                    print(error_msg)
                    sync_results['errors'].append(error_msg)

                print("=== 开始后处理 (社区摘要生成) ===")
                try:
                    # 修改为只生成社区摘要
                    await self.extract_community.generate_and_store_community_summaries()
                except Exception as e:
                    error_msg = f"后处理阶段 (社区摘要生成) 出错: {e}"
                    print(error_msg)
                    sync_results['errors'].append(error_msg)
            print(f"=== 同步完成 ===")
            print(f"处理文件: {sync_results['total_processed']}/{len(processed_results)}")
            print(f"清理删除文件: {sync_results['deleted_files']}")

        except Exception as e:
            error_msg = f"同步知识库时出错: {e}"
            print(error_msg)
            sync_results['errors'].append(error_msg)
            raise

        return sync_results
    async def _handle_entity_relation_summary(
        self,
        name_or_pair: Union[str, tuple[str, str]],
        description: str,
        max_length: int = 1000 # 可以根据需要或配置调整
    ) -> str:
        """
        (可选) 如果描述过长，调用 LLM 生成一个更精炼的摘要。
        模仿 nano-GraphRAG 的 _handle_entity_relation_summary 功能。
        """
        SUMMARIZE_PROMPT_ZH = """
        你是一个有帮助的助手，负责生成下面提供数据的综合摘要。
        给定一个或多个实体，以及一个关于相同实体或实体组的描述列表。
        请将所有这些描述连接成一个单一、全面的描述。确保包含从所有描述中收集到的信息。
        如果提供的描述存在矛盾，请解决这些矛盾并提供一个单一、连贯的摘要。
        请使用第三人称书写，并包含实体名称以便提供完整上下文。
        将最终描述的长度限制在 {max_length} 个词以内。

        #######
        -数据-
        实体: {entity_name}
        描述列表: {description_list}
        #######
        输出:
        """

        # 简单的长度检查，或者可以使用 tiktoken 精确计算 token 数
        # 这里用字符数粗略估计
        if len(description) < max_length * 2: # 粗略判断，如果不是很长就不摘要
             return description

        # 准备提示词
        # GRAPH_FIELD_SEP 用于连接 sources/descriptions，这里用来分割回列表
        description_list = description.split(GRAPH_FIELD_SEP)
        # 将列表重新格式化为字符串，每行一个描述，方便 LLM 理解
        formatted_description_list = "\n".join([f"- {desc}" for desc in description_list])

        # 确定实体名称用于提示词
        if isinstance(name_or_pair, tuple):
            # 对于关系 (src, tgt)
            entity_name_str = f"{name_or_pair[0]} -> {name_or_pair[1]}"
        else:
            # 对于实体
            entity_name_str = name_or_pair

        prompt = SUMMARIZE_PROMPT_ZH.format(
            entity_name=entity_name_str,
            description_list=formatted_description_list,
            max_length=max_length
        )

        try:
            print(f"    -> 描述过长，为 '{entity_name_str}' 调用 LLM 进行摘要...")
            # 调用 LLM API 生成摘要
            summary = await self.llm_api.chat_async(prompt)
            print(f"    -> 摘要生成完成。")
            return summary.strip()
        except Exception as e:
            print(f"    -> 为 '{entity_name_str}' 生成摘要时出错: {e}。返回原始描述。")
            # 如果摘要失败，返回原始描述
            return description
def _compute_content_hash(content: str, prefix: str = "chunk-") -> str:
    """为内容计算 MD5 哈希 ID"""
    hash_object = hashlib.md5(content.encode('utf-8'))
    return f"{prefix}{hash_object.hexdigest()}"


if __name__ == "__main__":
    import argparse
    from llm_api import LlmApi
    # import shutil  # 用于清理
    from SystemConfig import SystemConfig
    import os
    import asyncio
    import json


    async def test_complex_knowledge_base_scenario(test_dir_path: str = "test_data/complex_scenario"):
        """测试 KnowledgeBaseManager 处理复杂场景：多文档、多段落、重复实体、跨文档社区"""
        print("==================================================")
        print("=== 开始复杂场景测试 KnowledgeBaseManager ===")
        print("==================================================")

        # --- 1. 准备测试环境 ---
        print("1. 初始化配置和组件...")
        try:
            sys_config = SystemConfig()
            llm_api = LlmApi(sys_config)
            db_manager = DatabaseManager(sys_config, llm_api)
            kb_manager = KnowledgeBaseManager(db_manager, llm_api)
            print("   [完成] 初始化。")
        except Exception as e:
            print(f"   [失败] 初始化失败: {e}")
            return

        # --- 2. 准备复杂测试数据 ---
        print("2. 准备复杂测试数据...")

        if not os.path.exists(test_dir_path):
            os.makedirs(test_dir_path)
            print(f"   [完成] 创建测试目录: {test_dir_path}")

        # 定义测试文件内容
        test_files_content = {
            "doc_A.txt": """段落A1：人工智能基础概念
人工智能（Artificial Intelligence，AI）是计算机科学的一个核心分支，致力于探索和理解智能的本质。
其长远目标是研发出能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。
人工智能的发展深刻影响了现代社会的方方面面。

段落A2：自然语言处理与AI交互
自然语言处理（Natural Language Processing，NLP）是人工智能领域中一个至关重要的研究方向。
它赋予计算机理解和生成人类语言（如中文、英文）的能力。
这项技术极大地促进了人机交互的自然性和效率，是实现通用人工智能的关键一步。
""",
            "doc_B.txt": """段落B1：计算机视觉解析世界
计算机视觉（Computer Vision，CV）是人工智能的一个重要领域，其核心目标是训练计算机来解析、识别和理解图像与视频中的内容。
通过这项技术，计算机能够像人一样“看见”并理解视觉世界，是实现环境感知的关键。

段落B2：深度学习驱动视觉革命
深度学习（Deep Learning，DL）是机器学习的一个前沿分支，极大地推动了计算机视觉的发展。
它通过模仿生物神经网络的结构和功能，构建多层的计算模型，能够自动从海量图像数据中学习复杂的特征表示。
卷积神经网络（CNN）是深度学习在计算机视觉中最成功的应用模型之一。
""",
            "doc_C.txt": """段落C1：机器学习：AI的核心引擎
机器学习（Machine Learning，ML）是实现人工智能的核心途径与关键技术。
它使计算机系统能够利用算法解析数据，从中学习经验，并据此对未来的状态或行为做出预测或决策，而无需被明确编程。
机器学习是连接数据与智能的桥梁。

段落C2：边缘计算与AI协同
边缘计算（Edge Computing）是一种分布式计算范式，它将计算任务推向网络边缘，更靠近数据源或终端用户。
这种模式有效减少了数据传输延迟，提升了应用的响应速度和用户体验，同时增强了数据隐私和安全性。
边缘计算与人工智能的结合，为实时智能应用（如自动驾驶、智能安防）提供了强大的支撑。
"""
        }

        created_files = []
        for filename, content in test_files_content.items():
            file_path = os.path.join(test_dir_path, filename)
            if not os.path.exists(file_path):
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   [创建] 测试文件: {file_path}")
                created_files.append(file_path)
            else:
                print(f"   [使用] 现有测试文件: {file_path}")
                created_files.append(file_path)

        if not created_files:
            print("   [警告] 没有找到或创建任何测试文件。")
            return

        # --- 3. 执行完整的知识库同步 ---
        print("3. 执行完整的知识库同步 (sync_knowledge_base)...")
        try:
            # 调用 sync_knowledge_base，处理整个测试目录
            sync_result = await kb_manager.sync_knowledge_base([test_dir_path])

            total_processed = sync_result.get('total_processed', 0)
            errors = sync_result.get('errors', [])

            if total_processed > 0 and not errors:
                print("   [成功] 知识库同步流程完成。")

                # --- 4. 详细验证结果 ---
                print("4. 详细验证结果...")

                # --- 4.1 验证图结构 (Graph) ---
                print("  4.1 验证图结构 (__Entity__, RELATION)...")
                entities_check = db_manager.graph.query("MATCH (n:__Entity__) RETURN count(n) AS count")
                entities_count = entities_check[0]['count'] if entities_check else 0
                print(f"     - 发现 {entities_count} 个 __Entity__ 节点。")

                relations_check = db_manager.graph.query("MATCH ()-[r:RELATION]->() RETURN count(r) AS count")
                relations_count = relations_check[0]['count'] if relations_check else 0
                print(f"     - 发现 {relations_count} 个 RELATION 边。")

                # --- 4.2 验证社区 (Community) ---
                print("  4.2 验证社区 (Community)...")
                communities_check = db_manager.graph.query("MATCH (c:Community) RETURN count(c) AS count")
                communities_count = communities_check[0]['count'] if communities_check else 0
                print(f"     - 发现 {communities_count} 个 Community 节点。")

                # --- 4.3 验证社区摘要及属性 ---
                print("  4.3 验证社区摘要及关键属性 (summary, name, summary_embedding)...")

                # 查询所有 Community 节点及其属性
                comm_details_query = """
                MATCH (c:Community)
                RETURN 
                    c.id AS id,
                    c.name AS name, 
                    c.summary AS summary,
                    c.summary_embedding AS summary_embedding
                """
                comm_details_result = db_manager.graph.query(comm_details_query)

                valid_summary_comm_count = 0
                valid_name_comm_count = 0
                valid_embedding_comm_count = 0
                checked_comm_count = len(comm_details_result) if comm_details_result else 0

                if comm_details_result:
                    print(f"     - 检查 {checked_comm_count} 个 Community 节点...")
                    for record in comm_details_result:
                        cid = record['id']
                        name = record['name']
                        summary_str = record['summary']
                        embedding = record['summary_embedding']

                        print(f"       > 社区 ID {cid}:")

                        # 检查 summary (应为非空字符串，且是有效的JSON)
                        is_summary_valid = False
                        if summary_str and isinstance(summary_str, str):
                            try:
                                summary_data = json.loads(summary_str)
                                if isinstance(summary_data, dict) and "title" in summary_data:
                                    is_summary_valid = True
                                    print(f"         summary (JSON): 有效。")
                                else:
                                    print(f"         summary (JSON): 格式不正确或缺少 'title'。")
                            except json.JSONDecodeError:
                                print(f"         summary (JSON): 无法解析。")
                        else:
                            print(f"         summary (JSON): 为空或非字符串。")
                        if is_summary_valid: valid_summary_comm_count += 1

                        # 检查 name (应为非空字符串)
                        is_name_valid = False
                        if name and isinstance(name, str) and name.strip():
                            is_name_valid = True
                            print(f"         name: '{name}' (有效)。")
                        else:
                            print(f"         name: '{name}' (无效或为空)。")
                        if is_name_valid: valid_name_comm_count += 1

                        # 检查 summary_embedding (应为非空列表)
                        is_embedding_valid = False
                        if embedding is not None:
                            if isinstance(embedding, list) and len(embedding) > 0:
                                is_embedding_valid = True
                                print(f"         summary_embedding: 存在 ({len(embedding)} 维)。")
                            else:
                                print(f"         summary_embedding: 格式不正确 ({type(embedding)})。")
                        else:
                            print(f"         summary_embedding: 不存在 (None)。")
                        if is_embedding_valid: valid_embedding_comm_count += 1

                print(f"     - 带有效 summary 的社区: {valid_summary_comm_count}/{checked_comm_count}")
                print(f"     - 带有效 name 的社区: {valid_name_comm_count}/{checked_comm_count}")
                print(f"     - 带有效 summary_embedding 的社区: {valid_embedding_comm_count}/{checked_comm_count}")

                # --- 4.4 验证跨文档实体合并 (示例) ---
                print("  4.4 验证跨文档实体合并 (示例: '人工智能')...")
                # 查询 "人工智能" 实体的 sources 属性，应包含来自 doc_A, doc_B, doc_C 的 chunk_id
                ai_entity_query = """
                MATCH (e:__Entity__ {id: '人工智能'})
                RETURN e.sources AS sources, e.description AS description
                """
                ai_entity_result = db_manager.graph.query(ai_entity_query)
                if ai_entity_result:
                    sources_str = ai_entity_result[0]['sources']
                    description = ai_entity_result[0]['description']
                    print(f"     - 实体 '人工智能' 已找到。")
                    print(f"     - sources (原始): {sources_str}")
                    # 简单检查 sources 是否包含多个不同的 chunk_id (假设用 GRAPH_FIELD_SEP 分隔)
                    if sources_str and isinstance(sources_str, str):
                        source_list = sources_str.split(GRAPH_FIELD_SEP)  # 使用您定义的分隔符
                        unique_sources = list(set(source_list))
                        print(f"     - sources (解析后): {len(unique_sources)} 个唯一来源 ({unique_sources})。")
                        if len(unique_sources) >= 3:  # 预期至少来自3个不同文档块
                            print(f"     - [验证通过] '人工智能' 实体成功合并了来自多个文档的信息。")
                        else:
                            print(
                                f"     - [验证警告] '人工智能' 实体的来源数量 ({len(unique_sources)}) 可能低于预期 (>=3)。")
                    else:
                        print(f"     - [验证失败] '人工智能' 实体的 sources 属性无效。")

                    print(f"     - description 预览: {description[:100]}...")
                else:
                    print(f"     - [验证失败] 未找到实体 '人工智能'。")

                # --- 4.5 综合判断 ---
                print("  4.5 综合判断...")
                # 检查是否存在一个包含大部分核心AI实体的社区
                # (这是一个简化的检查，实际可能需要更复杂的图分析)
                core_ai_comm_query = """
                MATCH (c:Community)<-[:BELONGS_TO]-(e:__Entity__)
                WHERE e.id IN ['人工智能', '机器学习', '深度学习', '自然语言处理', '计算机视觉']
                WITH c, count(DISTINCT e) AS core_entity_count
                WHERE core_entity_count >= 4 // 预期至少包含4个核心实体
                RETURN c.id AS community_id, core_entity_count
                ORDER BY core_entity_count DESC
                LIMIT 1
                """
                core_ai_comm_result = db_manager.graph.query(core_ai_comm_query)
                if core_ai_comm_result:
                    core_comm_id = core_ai_comm_result[0]['community_id']
                    core_entity_cnt = core_ai_comm_result[0]['core_entity_count']
                    print(
                        f"   [验证亮点] 发现一个包含 {core_entity_cnt} 个核心AI实体的社区 (ID: {core_comm_id})。这表明跨文档的实体链接和社区聚类成功。")
                else:
                    print(
                        f"   [验证注意] 未找到包含足够多核心AI实体的单一社区。这可能意味着社区划分符合预期（多个小社区），或需要调整聚类参数。")

                if (entities_count > 5 and  # 预期至少有6-7个核心实体
                        relations_count > 5 and  # 预期有若干关系
                        communities_count >= 1 and  # 预期至少有1个社区
                        valid_summary_comm_count == checked_comm_count and
                        valid_name_comm_count == checked_comm_count and
                        valid_embedding_comm_count == checked_comm_count):

                    print("   [验证通过] 复杂场景测试成功：")
                    print("     - 多文档、多段落处理")
                    print("     - 实体识别与跨文档合并")
                    print("     - 关系抽取")
                    print("     - 社区发现 (含跨文档社区)")
                    print("     - 社区摘要生成与向量化")
                    print("   高级 GraphRAG 功能在复杂场景下表现符合预期！")

                elif (entities_count > 0 and
                      relations_count > 0 and
                      communities_count > 0):

                    print(
                        "   [验证警告] 核心组件已生成，但部分高级功能（如跨文档社区聚合、所有属性完整性）可能需要进一步调优或检查。")

                else:
                    print("   [验证失败] 核心知识组件 (实体/关系/社区) 未生成或生成不完整。")

            else:
                print("   [失败] 知识库同步流程失败或出错。")
                print(f"   处理文件数: {total_processed}")
                if errors:
                    print(f"   错误信息: {errors}")

        except Exception as e:
            print(f"   [异常] 处理过程中出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # --- 5. 清理 (可选，谨慎操作) ---
            # print("5. 清理测试数据...")
            # try:
            #     db_manager.graph.query("MATCH (n) DETACH DELETE n")
            #     print("   [完成] 数据库已清空。")
            #     if os.path.exists(test_dir_path):
            #         shutil.rmtree(test_dir_path)
            #         print(f"   [完成] 测试目录 {test_dir_path} 已删除。")
            # except Exception as e:
            #     print(f"   [错误] 清理过程中出错: {e}")

            # 关闭 LLM API 的 HTTP 客户端
            try:
                await llm_api.close()
                print("   [完成] LLM API 客户端已关闭。")
            except Exception as e:
                print(f"   [警告] 关闭 LLM API 客户端时出错: {e}")

        print("==================================================")
        print("=== 复杂场景测试 KnowledgeBaseManager 结束 ===")
        print("==================================================")


    # --- 运行测试 ---
    parser = argparse.ArgumentParser(description='复杂场景测试 KnowledgeBaseManager')
    parser.add_argument('--test_dir', type=str, default="test_data/complex_scenario",
                        help='用于测试的复杂场景目录路径 (默认: test_data/complex_scenario)')
    args = parser.parse_args()

    try:
        asyncio.run(test_complex_knowledge_base_scenario(args.test_dir))
    except KeyboardInterrupt:
        print("\n测试被用户中断。")
    except Exception as e:
        print(f"测试启动失败: {e}")
        import traceback

        traceback.print_exc()


