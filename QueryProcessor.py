import asyncio
import json
from typing import List, Optional, Tuple
from DatabaseManager import DatabaseManager
from llm_api import LlmApi


class QueryParam:
    """简化版 QueryParam，模拟 nano-GraphRAG 的参数"""

    def __init__(self, mode="local", **kwargs):
        self.mode = mode
        # 设置默认值，模仿 nano-GraphRAG 的 QueryParam
        self.top_k = kwargs.get("top_k", 5)  # for entity retrieval
        self.level = kwargs.get("level", 2)  # community level
        self.local_max_token_for_community_report = kwargs.get("local_max_token_for_community_report", 4000)
        self.local_max_token_for_text_unit = kwargs.get("local_max_token_for_text_unit", 4000)
        self.local_max_token_for_local_context = kwargs.get("local_max_token_for_local_context", 4000)
        self.local_community_single_one = kwargs.get("local_community_single_one", False)

        self.global_max_token_for_community_report = kwargs.get("global_max_token_for_community_report", 4000)
        self.global_max_consider_community = kwargs.get("global_max_consider_community", 50)
        self.global_min_community_rating = kwargs.get("global_min_community_rating", 1)
        self.global_special_community_map_llm_kwargs = kwargs.get("global_special_community_map_llm_kwargs", {})

        self.naive_max_token_for_text_unit = kwargs.get("naive_max_token_for_text_unit", 4000)

        self.response_type = kwargs.get("response_type", "Multiple Paragraphs")
        self.only_need_context = kwargs.get("only_need_context", False)

        # 可以添加更多参数
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


class QueryProcessor:
    """查询处理类，集成 GraphRAG 检索逻辑"""

    def __init__(self, db_manager: DatabaseManager, llm_api: LlmApi):
        self.db_manager = db_manager
        self.llm = llm_api

    async def _condense_question(self, question: str, chat_history: Optional[List[Tuple[str, str]]]) -> str:
        """
        根据对话历史，将当前问题浓缩为一个独立的查询问题。
        """
        if not chat_history:
            return question

        # 构建历史对话字符串
        history_str = "\n".join([f"用户: {q}\n助手: {a}" for q, a in chat_history])

        condense_prompt = f"""
根据以下对话历史和一个后续问题，请将后续问题重新表述为一个独立的完整问题。\
如果对话历史和后续问题关联很小，则以后续问题为准。

对话历史：
{history_str}

后续问题: {question}
独立完整的问题:
"""
        # 使用异步 LLM 调用
        try:
            condensed_question = await self.llm.chat_async(condense_prompt)
            print(f"原始问题: {question}")
            print(f"浓缩问题: {condensed_question}")
            return condensed_question.strip()
        except Exception as e:
            print(f"问题浓缩失败: {e}。使用原始问题。")
            return question

    async def _classify_query_type(self, question: str) -> str:
        """
        使用 LLM 对问题进行分类，决定是 local 还是 global 查询。
        """
        classify_prompt = f"""
你是一个用于检索增强生成（RAG）系统的AI助手，该系统基于相关领域资料的知识图谱。

请将以下问题分类到以下类别之一：

- "local": 问题具体、详细，寻求关于特定实体（如概念、人物、流程）、关系或与知识图谱节点和边紧密相关的信息。
           例如："什么是高内聚原则？", "敏捷开发的核心实践有哪些？"
- "global": 问题宽泛、主题性，或寻求对知识库大范围部分的概述、总结或分析。通常与理解社区或高层结构有关。
            例如："总结软件工程课程的主要内容。", "概述项目管理中的关键挑战。"

问题: {question}

请仅回答一个词："local" 或 "global"。
"""
        try:
            classification = await self.llm.chat_async(classify_prompt)
            classification = classification.strip().lower()
            if classification in ["local", "global"]:
                print(f"问题 '{question}' 被分类为: {classification}")
                return classification
            else:
                print(f"LLM分类结果 '{classification}' 无法识别，默认为 'local'。")
                return "local"
        except Exception as e:
            print(f"查询分类出错: {e}。默认为 'local'。")
            return "local"  # Default fallback

    async def _build_local_query_context(self, query: str, query_param: QueryParam) -> Optional[str]:
        """
        构建局部查询的上下文 (模仿 nano-GraphRAG 的 _build_local_query_context)
        """
        # 1. 实体检索 (使用 Neo4j 的向量索引)
        print(f"1/5: 检索相关实体...")
        try:
            vector_index = self.db_manager.get_vector_index()  # 获取实体向量索引
            # 注意：这里的 vector_index 是文档级别的，我们需要实体级别的。
            # 假设我们有一个方法或直接使用 db_manager.graph 来检索实体
            # 这里简化处理，直接使用图数据库的全文索引查找实体
            # 更精确的做法是为 __Entity__ 节点创建向量索引并查询
            entities_results = self.db_manager.graph.query(
                """
                CALL db.index.fulltext.queryNodes('entity', $query, {limit: $top_k})
                YIELD node, score
                RETURN node.name AS entity_name, node.description AS description, score
                ORDER BY score DESC
                """,
                {"query": query, "top_k": query_param.top_k}
            )

            if not entities_results:
                print("未找到相关实体。")
                return None

            entity_names = [r['entity_name'] for r in entities_results]
            print(f"   找到实体: {entity_names}")

        except Exception as e:
            print(f"实体检索失败: {e}")
            return None

        # 2. 获取实体详细信息和度数
        print(f"2/5: 获取实体详细信息...")
        node_datas = []
        node_names_for_query = []
        for r in entities_results:
            # Neo4jGraph 的 query 方法返回的是字典列表，可以直接使用
            node_data = {
                "entity_name": r['entity_name'],
                "description": r.get('description', ''),
                # 其他属性可以在需要时添加
            }
            node_datas.append(node_data)
            node_names_for_query.append(r['entity_name'])

        # 获取节点度数 (简化处理，实际可能需要更复杂的查询)
        try:
            degrees_query = """
            UNWIND $names AS name
            MATCH (n {name: name})
            OPTIONAL MATCH (n)-[r]-()
            RETURN n.name AS name, count(r) AS degree
            """
            degrees_result = self.db_manager.graph.query(degrees_query, {"names": node_names_for_query})
            degree_dict = {r['name']: r['degree'] for r in degrees_result}
            for node_data in node_datas:
                node_data['rank'] = degree_dict.get(node_data['entity_name'], 0)
        except Exception as e:
            print(f"获取节点度数失败: {e}")
            for node_data in node_datas:
                node_data['rank'] = 0

        # 3. 获取相关社区 (根据 BELONGS_TO 关系)
        print(f"3/5: 获取相关社区...")
        use_communities = []
        if node_datas:
            try:
                # 简化：查找与这些实体相关的文档，再查找文档所属的社区
                # 更直接的方法是实体直接关联到社区，但这需要在知识抽取时建立
                # 这里假设实体通过文档关联到社区
                community_query = """
                UNWIND $entity_names AS en
                MATCH (e {name: en})-[:MENTIONS]->(d:Document)-[:BELONGS_TO]->(c:Community)
                RETURN DISTINCT c.id AS community_id
                LIMIT 10
                """
                community_ids_result = self.db_manager.graph.query(community_query, {"entity_names": entity_names})
                community_ids = [r['community_id'] for r in community_ids_result]

                if community_ids:
                    # 获取社区报告内容 (这里假设社区节点有 report 属性，或有其他方式存储摘要)
                    # 由于没有 Community KV Storage, 我们直接从社区节点获取信息
                    # 实际应用中，这里应该是从 community_reports KV 存储中获取详细报告
                    communities_data_query = """
                    UNWIND $cids AS cid
                    MATCH (c:Community {id: cid})
                    // 假设社区节点存储了报告文本
                    RETURN c.id AS id, COALESCE(c.summary, c.id) AS report_string
                    LIMIT 5
                    """
                    communities_data_result = self.db_manager.graph.query(communities_data_query,
                                                                          {"cids": community_ids})

                    # 截断社区报告以适应 token 限制
                    # 这里简化处理，实际应计算 token 长度
                    total_report_length = 0
                    for c_data in communities_data_result:
                        report_text = f"社区 {c_data['id']}: {c_data['report_string']}"
                        if total_report_length + len(
                                report_text) > query_param.local_max_token_for_community_report * 4:  # 粗略估算
                            break
                        use_communities.append({"report_string": report_text})
                        total_report_length += len(report_text)

            except Exception as e:
                print(f"获取社区信息失败: {e}")

        # 4. 获取相关文本单元 (源文档块)
        print(f"4/5: 获取相关文本单元...")
        use_text_units = []
        if node_datas:
            try:
                # 查找提及这些实体的文档块
                text_query = """
                UNWIND $entity_names AS en
                MATCH (e {name: en})-[:MENTIONS]->(d:Document)
                RETURN d.id AS doc_id, d.text AS content
                LIMIT 20
                """
                text_results = self.db_manager.graph.query(text_query, {"entity_names": entity_names})

                # 去重并截断
                seen_contents = set()
                total_text_length = 0
                for t_data in text_results:
                    content = t_data['content']
                    if content in seen_contents:
                        continue
                    seen_contents.add(content)
                    if total_text_length + len(content) > query_param.local_max_token_for_text_unit * 4:  # 粗略估算
                        break
                    use_text_units.append({"content": content})
                    total_text_length += len(content)

            except Exception as e:
                print(f"获取文本单元失败: {e}")

        # 5. 获取相关关系 (边)
        print(f"5/5: 获取相关关系...")
        use_relations = []
        if node_datas:
            try:
                # 查找与这些实体相关的所有关系
                rel_query = """
                UNWIND $entity_names AS en
                MATCH (e {name: en})-[r]-(neighbor)
                WHERE NOT e = neighbor
                RETURN e.name AS source, neighbor.name AS target, type(r) AS rel_type, COALESCE(r.description, '') AS description, COALESCE(r.strength, 1) AS strength
                LIMIT 30
                """
                rel_results = self.db_manager.graph.query(rel_query, {"entity_names": entity_names})

                # 去重并截断
                seen_rels = set()
                total_rel_length = 0
                for r_data in rel_results:
                    rel_key = (r_data['source'], r_data['target'], r_data['rel_type'])
                    if rel_key in seen_rels:
                        continue
                    seen_rels.add(rel_key)
                    desc = f"{r_data['source']} --{r_data['rel_type']}--> {r_data['target']}. {r_data['description']}"
                    if total_rel_length + len(desc) > query_param.local_max_token_for_local_context * 4:  # 粗略估算
                        break
                    use_relations.append({
                        "src_tgt": (r_data['source'], r_data['target']),
                        "description": desc,
                        "weight": r_data['strength']
                        # "rank" 需要计算，这里简化
                    })
                    total_rel_length += len(desc)

            except Exception as e:
                print(f"获取关系失败: {e}")

        print(
            f"构建上下文: 使用了 {len(node_datas)} 个实体, {len(use_communities)} 个社区, {len(use_relations)} 个关系, {len(use_text_units)} 个文本单元")

        # --- 构造 Context 字符串 ---
        # Entities
        entites_section_list = [["id", "entity", "type", "description", "rank"]]
        for i, n in enumerate(node_datas):
            # Neo4j 中实体类型可能存储在不同的属性中，这里假设是 `type` 或 `entity_type`
            entity_type = n.get("entity_type", n.get("type", "未知类型"))
            entites_section_list.append(
                [
                    i,
                    n["entity_name"],
                    entity_type,
                    n.get("description", "无描述"),
                    n["rank"],
                ]
            )
        entities_context = "\n".join([",".join(map(str, row)) for row in entites_section_list])

        # Relationships
        relations_section_list = [
            ["id", "source", "target", "description", "weight"]  # 简化，去掉 rank
        ]
        for i, e in enumerate(use_relations):
            relations_section_list.append(
                [
                    i,
                    e["src_tgt"][0],
                    e["src_tgt"][1],
                    e["description"],
                    e["weight"],
                ]
            )
        relations_context = "\n".join([",".join(map(str, row)) for row in relations_section_list])

        # Communities
        communities_section_list = [["id", "content"]]
        for i, c in enumerate(use_communities):
            communities_section_list.append([i, c["report_string"]])
        communities_context = "\n".join([",".join(map(str, row)) for row in communities_section_list])

        # Sources/TextUnits
        text_units_section_list = [["id", "content"]]
        for i, t in enumerate(use_text_units):
            text_units_section_list.append([i, t["content"]])
        text_units_context = "\n".join([",".join(map(str, row)) for row in text_units_section_list])

        final_context = f"""
-----报告-----
```csv
{communities_context}
```
-----实体-----
```csv
{entities_context}
```
-----关系-----
```csv
{relations_context}
```
-----来源-----
```csv
{text_units_context}
```
"""
        return final_context

    async def _local_query(self, query: str, query_param: QueryParam) -> str:
        """
        局部检索：基于实体、关系、社区和文本单元进行详细查找。
        """
        context = await self._build_local_query_context(query, query_param)

        if query_param.only_need_context:
            return context if context else "未生成上下文。"

        if context is None:
            return "根据数据库资料得出：未找到与查询相关的信息。"

        sys_prompt = f"""
你是一个智能助手，请根据以下从知识库中检索到的信息，准确、简洁地回答用户的问题。

检索到的信息分为以下几个部分：

1.  **报告 (Reports)**: 与查询相关的社区摘要或报告。
2.  **实体 (Entities)**: 查询涉及的核心概念、人物、组织等，包括它们的描述和重要性排名。
3.  **关系 (Relationships)**: 实体之间的关联信息。
4.  **来源 (Sources)**: 包含上述信息的原始文档片段。

请综合所有信息回答问题。如果信息不足以回答，请说明。
回答请使用自然语言，保持简洁。
"""

        full_prompt = f"{sys_prompt}\n\n参考信息:\n{context}\n\n问题: {query}\n\n回答:"

        try:
            response = await self.llm.chat_async(full_prompt)
            return f"根据数据库资料得出：\n{response}"
        except Exception as e:
            return f"生成答案时出错: {e}"

    async def _global_query(self, query: str, query_param: QueryParam) -> str:
        """
        全局检索：基于社区及其关联文档进行高层次分析。
        由于未生成社区报告，直接聚合社区内文档内容进行分析。
        """
        print("执行全局查询...")
        try:
            # 1. 获取所有社区节点及其基本信息
            #    假设 Community 节点有 id 属性
            community_nodes_query = """
                MATCH (c:Community)
                WHERE c.level <= $level // 使用 QueryParam 中的 level
                RETURN c.id AS community_id
                ORDER BY c.id // 或其他排序依据，如文档数量
                LIMIT $max_consider // 使用 QueryParam 中的 global_max_consider_community
                """
            community_nodes_result = self.db_manager.graph.query(
                community_nodes_query,
                {
                    "level": query_param.level,
                    "max_consider": query_param.global_max_consider_community
                }
            )

            community_ids = [record['community_id'] for record in community_nodes_result]

            if not community_ids:
                return "根据数据库资料得出：未找到任何社区信息进行全局分析。"

            print(f"获取到 {len(community_ids)} 个社区用于分析。")

        except Exception as e:
            error_msg = f"获取社区节点失败: {e}"
            print(error_msg)
            return f"根据数据库资料得出：{error_msg}"

        # 2. 为每个社区聚合其关联的文档内容
        print("聚合社区文档内容...")
        community_data_list = []  # 存储 {id, content} 字典
        total_content_token_estimate = 0
        max_total_tokens = query_param.global_max_token_for_community_report  # 复用此参数

        for cid in community_ids:
            try:
                # 获取属于该社区的文档内容
                docs_query = """
                    MATCH (c:Community {id: $cid})<-[:BELONGS_TO]-(d:Document)
                    RETURN d.text AS text
                    """
                docs_result = self.db_manager.graph.query(docs_query, {"cid": cid})

                # 简单聚合文档内容
                # TODO: 可以考虑只取前N个最重要的文档，或进行摘要
                aggregated_content = "\n---\n".join([record['text'] for record in docs_result if record['text']])

                # 粗略估算 token 并进行截断
                content_token_estimate = len(aggregated_content)  # 粗略估算
                if total_content_token_estimate + content_token_estimate > max_total_tokens and community_data_list:
                    print(f"  社区内容总大小接近限制，停止添加更多社区。")
                    break

                community_data_list.append({
                    "id": cid,
                    "content": aggregated_content[:max_total_tokens // 2]  # 对单个社区内容也做一定截断
                })
                total_content_token_estimate += content_token_estimate

            except Exception as e:
                print(f"  聚合社区 {cid} 的文档内容时出错: {e}")
                # 可以选择跳过该社区或添加一个错误标记
                continue

        if not community_data_list:
            return "根据数据库资料得出：未能聚合任何社区的文档内容进行分析。"

        print(f"共聚合了 {len(community_data_list)} 个社区的内容。")

        # 3. Map 阶段: 让 LLM 分析每个社区的内容与查询的相关性
        print("Map阶段：分析社区内容相关性...")
        all_points = []
        # 为了防止一次发送太多内容给 LLM，可以分批处理社区
        # 这里简化处理，一次性发送所有社区内容
        # 构造社区内容列表字符串
        communities_section_list = [["id", "content"]]
        for i, c_data in enumerate(community_data_list):
            communities_section_list.append([c_data['id'], c_data['content']])
        # 确保内容不会过长导致 LLM 处理失败，这里可以再加一层截断或分批
        communities_context = "\n".join(
            [f"{row[0]},{row[1][:500]}..." if len(row[1]) > 500 else f"{row[0]},{row[1]}" for row in
             communities_section_list])  # 再次简化截断

        map_prompt = f"""
    你是一个分析专家，请分析以下社区文档内容列表，并找出与用户问题直接相关的关键点。

    列表中的每一行包含：
    - id: 社区的ID
    - content: 该社区内所有相关文档内容的聚合

    请执行以下操作：
    1.  仔细阅读每个社区的聚合内容。
    2.  筛选出与问题 “{query}” 最相关的几个社区。
    3.  为每个相关社区，总结出1-3个直接回答问题或对问题有重要贡献的核心要点。
    4.  每个要点应简洁明了，并包含其来自哪个社区（id）。

    请以严格的JSON格式返回结果，结构如下：
    {{
        "points": [
            {{"id": "社区ID1", "description": "社区ID1中的要点1"}},
            {{"id": "社区ID2", "description": "社区ID2中的要点2"}},
            ...
        ]
    }}

    列表:
    ```csv
    {communities_context}
    ```

    问题: {query}

    JSON结果:
    """
        try:
            map_response = await self.llm.chat_async(map_prompt)
            # 尝试解析JSON
            import json
            try:
                map_data = json.loads(map_response)
                points = map_data.get("points", [])
                all_points.extend(points)
            except json.JSONDecodeError:
                error_msg = f"Map阶段LLM响应不是有效JSON。响应内容：{map_response[:200]}..."
                print(f"  {error_msg}")
                # 可以选择返回部分结果或错误信息
                # return f"根据数据库资料得出：{error_msg}"
        except Exception as e:
            error_msg = f"Map阶段调用LLM失败: {e}"
            print(f"  {error_msg}")
            # return f"根据数据库资料得出：{error_msg}"

        if not all_points:
            return "根据数据库资料得出：未能从社区信息中分析出与问题相关的要点。"

        print(f"Map阶段完成，共获得 {len(all_points)} 个要点。")

        # 4. Reduce 阶段: 整合分析结果
        print("Reduce阶段：整合分析结果...")
        # 将要点按社区ID分组
        points_by_community = {}
        for point in all_points:
            cid = point.get('id', 'Unknown')
            if cid not in points_by_community:
                points_by_community[cid] = []
            points_by_community[cid].append(point.get('description', '无描述'))

        # 构造用于 Reduce 的上下文
        points_context_parts = []
        for cid, descriptions in points_by_community.items():
            points_context_parts.append(f"----社区 {cid}----")
            for desc in descriptions:
                points_context_parts.append(f"- {desc}")
        points_context = "\n".join(points_context_parts)

        if query_param.only_need_context:
            return points_context

        if not points_context.strip():
            return "根据数据库资料得出：整合后的信息为空。"

        reduce_prompt = f"""
    你是一个总结专家。用户提出了一个问题：{query}

    你的任务是根据下面提供的社区分析要点，生成一个连贯、全面且紧扣问题的总结回答。

    请遵守以下规则：
    1.  仔细阅读所有要点。
    2.  去除重复信息。
    3.  将信息组织成逻辑清晰的段落。
    4.  回答必须直接针对用户的问题。
    5.  使用自然、流畅的中文书面语。
    6.  保持简洁，突出重点。

    分析要点:
    {points_context}

    请生成最终的总结回答:
    """

        try:
            reduce_response = await self.llm.chat_async(reduce_prompt)
            return f"根据数据库资料得出：\n{reduce_response}"
        except Exception as e:
            error_msg = f"Reduce阶段调用LLM生成最终答案时出错: {e}"
            print(error_msg)
            return f"根据数据库资料得出：{error_msg}"

    async def query(self, question: str, chat_history: Optional[List[Tuple[str, str]]] = None) -> str:
        """
        主查询入口：处理问题，决定检索类型，并调用相应检索器。
        保持与原接口兼容。
        """
        print(f"收到查询: '{question}'")

        # 步骤 1: 问题浓缩 (Query Condensation)
        final_query = await self._condense_question(question, chat_history)

        # 步骤 2: 决定查询类型 (Query Type Decision)
        query_mode = await self._classify_query_type(final_query)

        # 步骤 3: 调用具体检索器 (Invoke Specific Retriever)
        # 使用默认参数，可以根据需要调整
        query_param = QueryParam(mode=query_mode)

        if query_mode == "local":
            return await self._local_query(final_query, query_param)
        elif query_mode == "global":
            return await self._global_query(final_query, query_param)
        else:
            # 理论上不会到达这里，因为 classify 只返回 local/global
            return f"错误: 未知的查询模式 '{query_mode}'。"
