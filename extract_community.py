import asyncio
import logging
import json,re
from typing import List

log = logging.getLogger(__name__)

class ExtractCommunity:
    """
    负责执行基于图的社区发现和后处理任务，如摘要生成。
    """

    def __init__(self, db_manager, llm_api):
        self.db_manager = db_manager
        self.llm_api = llm_api

    def perform_graph_based_clustering(self):
        """
        在 Neo4j 图数据库中，对 __Entity__ 节点和 RELATION 边执行基于图的 Leiden 社区发现。
        使用 Neo4j GDS 库。
        """
        print("开始执行基于图的 Leiden 社区发现...")
        try:
            print("  0. 检查并清理旧的 'entity_graph' 投影 (如果存在)...")
            try:
                # 尝试删除名为 'entity_graph' 的图投影（如果它已存在）
                drop_query = "CALL gds.graph.drop('entity_graph', false)" #false表示如果图不存在不抛出错误
                self.db_manager.graph.query(drop_query)
                print("     成功删除旧的 'entity_graph' 投影。")
            except Exception as e:
                # 如果图不存在，drop 会抛出错误，这里可以忽略或记录为信息
                # 例如，错误信息可能是 "Graph 'entity_graph' does not exist"
                log.info(f"     没有找到需要删除的旧 'entity_graph' 投影 (或删除时出错，但这通常是正常的): {e}")
                # print(f"     信息: {e}") # 可选：打印信息日志

            # 1. 创建图投影 (投影所有 __Entity__ 节点和 RELATION 边)
            #    并包含用于加权的属性
            #    关系为无向 (UNDIRECTED)
            print("  1. 创建图投影 'entity_graph'...")
            project_query = """
            CALL gds.graph.project(
              'entity_graph',
              '__Entity__',  // 节点标签
              {
                // 指定边类型为 'RELATION'，并设置为无向图 (UNDIRECTED)
                RELATION: {
                    type: 'RELATION',
                    orientation: 'UNDIRECTED', // <-- 关键修改：指定为无向
                    properties: ['strength']    // 包含关系的 strength 属性
                }
              },
              {
                // 为节点指定要包含的属性
                nodeProperties: ['embedding'] // 包含节点的 embedding 属性 (如果存储了)
              }
            )
            YIELD graphName, nodeCount, relationshipCount
            RETURN graphName, nodeCount, relationshipCount
            """
            project_result = self.db_manager.graph.query(project_query)
            print(f"     投影完成: {project_result}")

            # 2. 运行 Leiden 算法并把社区ID写回原节点属性
            print("  2. 运行 Leiden 算法...")
            # 注意：Leiden 算法本身可能不直接使用边权重来影响聚类。
            # 如果需要利用 strength 影响聚类，可以考虑切换到支持权重的算法，如 Louvain。
            leiden_query = """
             CALL gds.leiden.write('entity_graph', {
               writeProperty: 'community_id_leiden'
               // relationshipWeightProperty: 'strength' // Leiden 可能不支持或不常用此参数
             })
             YIELD communityCount, modularity
             RETURN communityCount, modularity
             """

            # --- 可选：如果确定要使用权重影响社区发现，可以切换到 Louvain ---
            # leiden_query = """
            # CALL gds.louvain.write('entity_graph', {
            #   writeProperty: 'community_id_louvain', // 使用不同的属性名以区分
            #   relationshipWeightProperty: 'strength', // Louvain 支持关系权重
            #   includeIntermediateCommunities: false
            # })
            # YIELD communityCount, modularity, modularizationTime
            # RETURN communityCount, modularity, modularizationTime
            # """
            # --- 可选结束 ---

            leiden_result = self.db_manager.graph.query(leiden_query)
            print(f"     Leiden 算法完成: {leiden_result}")

            # 3. (推荐) 创建 :Community 节点和 :BELONGS_TO 关系以获得更清晰的图模型
            print("  3. 创建 :Community 节点和 :BELONGS_TO 关系...")

            # 3a. 为每个发现的社区创建一个 :Community 节点
            create_comm_query = """
            CALL apoc.periodic.iterate(
              "MATCH (n:__Entity__) WHERE n.community_id_leiden IS NOT NULL RETURN DISTINCT n.community_id_leiden AS cid",
              "MERGE (c:Community {id: cid})",
              {batchSize: 1000}
            )
            YIELD batches, total
            RETURN batches, total
            """
            self.db_manager.graph.query(create_comm_query)
            print("     :Community 节点创建完成。")

            # 3b. 为每个 __Entity__ 节点创建指向其社区节点的关系
            create_rel_query = """
            CALL apoc.periodic.iterate(
              "MATCH (n:__Entity__) WHERE n.community_id_leiden IS NOT NULL RETURN n",
              "MATCH (c:Community {id: n.community_id_leiden}) MERGE (n)-[:BELONGS_TO]->(c)",
              {batchSize: 1000}
            )
            YIELD batches, total
            RETURN batches, total
            """
            self.db_manager.graph.query(create_rel_query)
            print("     :BELONGS_TO 关系创建完成。")

            print("基于图的 Leiden 社区发现完成。")

            # (可选) 清理：在使用完图后将其从 GDS 内存中移除
            print("  4. 清理图投影 'entity_graph'...")
            try:
                cleanup_query = "CALL gds.graph.drop('entity_graph')"
                self.db_manager.graph.query(cleanup_query)
                print("     图投影 'entity_graph' 已从内存中移除。")
            except Exception as e:
                print(f"     清理图投影时出错 (可忽略): {e}")
                log.warning(f"清理图投影时出错: {e}")

        except Exception as e:
            error_msg = f"执行基于图的社区发现时出错: {e}"
            print(error_msg)
            log.error(error_msg)
            # 根据需要决定是否重新抛出异常
            # raise

    # --- 后处理摘要生成 ---

    async def generate_and_store_community_summaries(self):
        """为所有基于图的 :Community 节点生成并存储摘要。"""
        print("开始生成基于图的社区摘要...")
        try:
            # 查询所有 Community 节点 ID
            community_ids_result = self.db_manager.graph.query("MATCH (c:Community) RETURN c.id AS id")
            community_ids: List[int] = [record['id'] for record in community_ids_result]

            if not community_ids:
                print("   未找到任何社区，跳过社区摘要生成。")
                return

            print(f"   发现 {len(community_ids)} 个社区。")
            summary_tasks = []
            for cid in community_ids:
                task = self._summarize_single_community(cid)
                summary_tasks.append(task)

            if not summary_tasks:
                print("   没有需要生成摘要的社区。")
                return

            print(f"   开始为 {len(summary_tasks)} 个社区并发生成摘要...")
            summary_results = await asyncio.gather(*summary_tasks, return_exceptions=True)

            store_tasks = []
            for result in summary_results:
                if isinstance(result, Exception):
                    print(f"   生成社区摘要时出错: {result}")
                    log.error(f"生成社区摘要时出错: {result}")
                    continue
                if result:
                    community_id, summary_json_str = result
                    # 可以选择存储原始JSON字符串或转换为文本
                    # 这里存储JSON字符串
                    store_task = asyncio.create_task(self._store_community_summary(community_id, summary_json_str))
                    store_tasks.append(store_task)

            if store_tasks:
                print(f"   开始存储 {len(store_tasks)} 个社区摘要...")
                await asyncio.gather(*store_tasks, return_exceptions=True)

        except Exception as e:
            error_msg = f"获取社区列表或生成社区摘要时发生未知错误: {e}"
            print(error_msg)
            log.error(error_msg)
            raise
        print("   基于图的社区摘要生成与存储完成。")

    async def _summarize_single_community(self, community_id: int):
        """为单个基于图的社区生成摘要 (使用精简版中文提示词)"""
        COMMUNITY_REPORT_PROMPT_ZH = """
        你是一个AI助手，负责根据一个社区内的实体信息生成综合报告。

        # 目标
        根据以下社区内实体的列表及其描述，生成一份关于此社区的综合报告。
        报告将用于了解该社区的核心主题和关键信息。

        # 报告结构
        报告应包含以下部分：
        - 标题: 简短且具体的社区名称，代表其关键实体。
        - 摘要: 社区整体结构、实体间关系及显著信息的执行摘要。
        - 重要性评分: 一个 0-10 之间的浮点数，代表社区的重要性。
        - 评分解释: 用一句话解释重要性评分。
        - 详细发现: 5-10个关于社区的关键见解。每个见解包含一个简短摘要和多段解释性文本。

        以严格的JSON格式返回结果，结构如下：
        {{
            "title": "<报告标题>",
            "summary": "<执行摘要>",
            "rating": <重要性评分>,
            "rating_explanation": "<评分解释>",
            "findings": [
                {{
                    "summary": "<见解1摘要>",
                    "explanation": "<见解1解释>"
                }},
                {{
                    "summary": "<见解2摘要>",
                    "explanation": "<见解2解释>"
                }}
            ]
        }}

        # 要求
        - 使用中文回答。
        - 根据提供的实体信息生成报告，不要编造内容。
        - 详细发现部分应具体、信息丰富。
        - 重要性评分应反映社区内实体的整体重要性。
        - 最终报告以一个合法的、可解析的JSON对象返回。

        # 输入实体信息
        {input_text}

        输出:
        """
        try:
            # 查询社区内的所有实体及其描述
            entities_query = """
            MATCH (c:Community {id: $community_id})<-[:BELONGS_TO]-(e:__Entity__)
            RETURN e.id AS name, e.description AS description // <-- 关键修改：使用 e.id AS name
            LIMIT 100 // 防止社区过大导致 Prompt 过长
            """
            entities_result = self.db_manager.graph.query(entities_query, {"community_id": community_id})
            print(f"DEBUG: 查询社区内的所有实体及其描述{entities_result}")
            if not entities_result:
                log.info(f"社区 {community_id} 没有找到关联的实体。")
                print(f"   社区 {community_id} 没有找到关联的实体。")
                # 可以返回一个默认摘要，或空字符串
                return community_id, '{"title": "空社区", "summary": "该社区内未找到任何实体。", "rating": 0.0, "rating_explanation": "社区内无实体。", "findings": []}'

            # 格式化实体信息作为 Prompt 的输入
            entity_lines = [f"{r['name']}: {r['description']}" for r in entities_result]
            combined_input = "\n".join(entity_lines)
            # 对 combined_input 进行转义，防止其中的 { 和 } 干扰 str.format ---
            escaped_combined_input = combined_input.replace("{", "{{").replace("}", "}}")
            print(f"DEBUG: 即将调用 LLM (社区 {community_id}), escaped_combined_input为：\n {escaped_combined_input}")
            # 使用精简版中文提示词
            prompt = COMMUNITY_REPORT_PROMPT_ZH.format(input_text=escaped_combined_input)
            print(f"DEBUG: 即将调用 LLM (社区 {community_id}), Prompt为：\n {combined_input}")
            try:
                raw_response = await self.llm_api.chat_async(prompt)
                print(f"DEBUG: 成功收到来自 LLM 的响应 (社区 {community_id}), 响应长度: {len(raw_response)} 字符")
                print(f"DEBUG: LLM为社区{community_id}返回的原始响应前100个字符: '{raw_response[:100]}...'")  # 打印前100字符
            except Exception as llm_call_error:
                print(
                    f"DEBUG: 调用 LLM (社区 {community_id}) 时发生异常: {type(llm_call_error).__name__}: {llm_call_error}")
                # 重新抛出，让外层的 except Exception 捕获
                raise
            # 调用 LLM 生成报告 (假设 chat_async 返回字符串)
            raw_response = await self.llm_api.chat_async(prompt)
            print(f"DEBUG: LLM为社区{community_id}返回的原始响应: '{raw_response}'")
            summary_json_str = raw_response  # 默认使用原始回复
            try:
                # 尝试直接解析整个回复（如果它已经是纯JSON）
                json.loads(raw_response)
                print(f"   成功为社区 {community_id} 生成JSON格式摘要 (直接解析)。")
            except json.JSONDecodeError:
                # 如果直接解析失败，尝试使用正则表达式提取 JSON 代码块
                # 匹配 ```json ... ``` 或 ```{ ... }``` 或直接的 {...} (在行首)
                json_match = re.search(r'```(?:json)?\s*({.*?})\s*```', raw_response, re.DOTALL)
                if not json_match:
                    # 如果代码块没找到，尝试匹配行首的 { ... } 结构 (较弱的匹配)
                    # 注意：re.DOTALL 使 . 匹配换行符，但这个模式可能不够鲁棒
                    # 更鲁棒的方法是匹配配对的大括号，但这用正则较复杂
                    # 这里提供一个简化版，可能需要根据实际情况调整
                    # 例如，只匹配最外层的大括号内容，假设它不跨行或简单处理
                    # 为简化，我们只尝试代码块匹配
                    pass

                if json_match:
                    summary_json_str = json_match.group(1)  # 提取第一个捕获组（大括号内的内容）
                    try:
                        # 再次尝试解析提取出的 JSON 字符串
                        json.loads(summary_json_str)
                        print(f"   成功为社区 {community_id} 生成JSON格式摘要 (提取解析)。")
                    except json.JSONDecodeError as je2:
                        log.warning(f"社区 {community_id} 的LLM输出中提取的JSON仍无效: {je2}")
                        # 提取了但还是无效，回退到错误JSON
                        summary_json_str = '{"title": "生成失败", "summary": "社区摘要生成失败，提取的输出非JSON格式。", "rating": 0.0, "rating_explanation": "生成失败。", "findings": []}'
                else:
                    log.warning(f"社区 {community_id} 的LLM输出中未找到JSON代码块。")
                    # 没找到，回退到错误JSON
                    summary_json_str = '{"title": "生成失败", "summary": "社区摘要生成失败，输出中未找到JSON结构。", "rating": 0.0, "rating_explanation": "生成失败。", "findings": []}'

            return community_id, summary_json_str

        except Exception as e:
            error_msg = f"调用 LLM 为社区 {community_id} 生成摘要时出错: {e}"
            print(error_msg)
            log.error(error_msg)
            raise
    async def _store_community_summary(self, community_id: int, summary_json_str: str):
        """将单个社区摘要 (JSON字符串) 存储到 Neo4j"""
        try:
            # 检查 Community 节点是否存在
            check_query = "MATCH (c:Community {id: $community_id}) RETURN c.id AS id LIMIT 1"
            check_result = self.db_manager.graph.query(check_query, {"community_id": community_id})

            if not check_result:
                warning_msg = f"警告: 在尝试存储摘要时未找到 ID 为 '{community_id}' 的 Community 节点。"
                print(warning_msg)
                log.warning(warning_msg)
                return
            # 解析 JSON 以提取 title ---
            community_name = f"Community {community_id}"  # 默认名称
            try:
                # 解析传入的 JSON 字符串
                summary_data = json.loads(summary_json_str)
                # 提取 title
                community_name = summary_data.get("title", community_name)
                print(f"   成功从摘要中提取社区名称: '{community_name}' (社区 ID: {community_id})")
            except json.JSONDecodeError as je:
                error_msg = f"   警告: 无法解析社区 {community_id} 的摘要 JSON 以提取名称: {je}"
                print(error_msg)
                log.warning(error_msg)
                summary_data = None
                # 即使解析失败，我们仍然存储摘要和默认名称
            # 为社区摘要生成向量 ---
            summary_embedding = None
            try:
                # 这里我们使用 title + summary 的组合作为向量的输入文本
                # summary_data 已在上面的 try 块中解析，如果解析失败则为 None
                if summary_data and isinstance(summary_data, dict):
                    summary_text_for_embedding = f"{summary_data.get('title', '')} {summary_data.get('summary', '')}"
                else:
                    # 如果解析失败或 summary_data 无效，则使用原始 JSON 字符串
                    summary_text_for_embedding = summary_json_str

                if summary_text_for_embedding.strip():
                    summary_embedding = await self.db_manager.embeddings.embed_one_async(summary_text_for_embedding)
                    print(f"   成功为社区 {community_id} 的摘要生成向量。")
                else:
                    print(f"   警告: 社区 {community_id} 的摘要文本为空，无法生成向量。")
            except Exception as e:
                error_msg = f"   警告: 为社区 {community_id} 的摘要生成向量时出错: {e}"
                print(error_msg)
                log.warning(error_msg)
                # 即使向量生成失败，我们仍然存储摘要和名称
            # 存储摘要 (作为 JSON 字符串)
            update_query = """
            MATCH (c:Community {id: $community_id})
            SET c.summary = $summary_json_str,          // 存储原始JSON字符串
                c.name = $community_name                // 存储提取的名称
            """
            # 只有在成功生成向量时才添加 SET c.summary_embedding = ...
            parameters = {
                "community_id": community_id,
                "summary_json_str": summary_json_str,
                "community_name": community_name
                # "summary_embedding": summary_embedding # 先不放在这里
            }

            # --- 新增：有条件地添加 embedding 到 SET 子句和参数中 ---
            if summary_embedding is not None:
                update_query += ",\n    c.summary_embedding = $summary_embedding"
                parameters["summary_embedding"] = summary_embedding  # 直接传递 list
            # --- 新增结束 ---

            # 确保 SET 子句正确结束
            update_query += "\nRETURN c.id AS id"

            update_result = self.db_manager.graph.query(update_query, parameters)

            if update_result:
                updated_community_id = update_result[0]['id']
                print(f"   成功为社区 {community_id} 存储摘要、名称和向量。")
            else:
                warning_msg = f"   警告: 社区摘要存储查询执行了，但未返回更新结果 (community_id: {community_id})。"
                print(warning_msg)
                log.warning(warning_msg)

        except Exception as e:
            error_msg = f"!!! 存储社区 {community_id} 的摘要时出错: {e}"
            print(error_msg)
            log.error(error_msg)

