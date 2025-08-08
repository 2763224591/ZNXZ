from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
import re
from tqdm.asyncio import tqdm_asyncio


# ================================
# 2. 图转换器类
# ================================
class GraphTransformer:
    """图转换器"""

    def __init__(self, llm_api):
        self.llm = llm_api
        self.embedding = llm_api  # 你的 Text2VecEmbedding 实例

    async def _extract_graph_data(self, doc):
        """异步 LLM 调用"""
        tuple_delimiter = "|TUPLE|"
        record_delimiter = "|RECORD|"
        completion_delimiter = "|END|"
        entity_types = "ORGANIZATION,PERSON,GEO,CONCEPT,PROCESS"
        extract_prompt = f"""
        -目标-
        给定与当前活动可能相关的文本文档及实体类型列表，从文本中识别所有对应类型的实体及其相互关系。

        -步骤-
        1. 识别所有实体。对每个实体提取：
        - entity_name: 实体名称（中文，不可翻译的姓名代号等使用英文大写）
        - entity_type: 实体类型（从[{entity_types}]中选择）
        - entity_description: 实体属性与行为的完整描述
        格式：("entity"{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>)

        2. 基于步骤1识别存在明确关联的实体对(source_entity, target_entity)，为每对关系提取：
        - source_entity: 源实体名称（与步骤1一致）
        - target_entity: 目标实体名称（与步骤1一致）
        - relationship_description: 关系说明
        - relationship_strength: 关系强度数值（0-10分）
        格式：("relationship"{tuple_delimiter}<source_entity>{tuple_delimiter}<target_entity>{tuple_delimiter}<relationship_description>{tuple_delimiter}<relationship_strength>)

        3. 以中文输出由步骤1-2提取的所有实体和关系，使用**{record_delimiter}**作为分隔符

        4. 完成后输出{completion_delimiter}

        ######################
        -示例-
        ######################
        实体类型: ORGANIZATION,PERSON
        文本: TechCorp公司CEO张伟将于下周发布新产品，市场部预计销量将超过百万。

        输出:
        ("entity"{tuple_delimiter}TECHCORP{tuple_delimiter}ORGANIZATION{tuple_delimiter}发布新产品的科技公司)
        {record_delimiter}
        ("entity"{tuple_delimiter}张伟{tuple_delimiter}PERSON{tuple_delimiter}TechCorp公司的首席执行官)
        {record_delimiter}
        ("entity"{tuple_delimiter}市场部{tuple_delimiter}ORGANIZATION{tuple_delimiter}TechCorp的市场部门，负责预测产品销量)
        {record_delimiter}
        ("relationship"{tuple_delimiter}张伟{tuple_delimiter}TECHCORP{tuple_delimiter}张伟是TechCorp的CEO{tuple_delimiter}9)
        {record_delimiter}
        ("relationship"{tuple_delimiter}市场部{tuple_delimiter}TECHCORP{tuple_delimiter}市场部是TechCorp的组织部门{tuple_delimiter}8)
        {completion_delimiter}
        ######################
        -真实数据-
        ######################
        实体类型: {entity_types}
        文本: {doc.page_content}
        ######################
        输出:"""
        continue_prompt = "在上次提取中遗漏了许多实体。使用相同的格式将它们添加到下面：\n"
        loop_prompt = "似乎仍然遗漏了一些实体。是否仍有实体需要添加，你只能回答 YES | NO。\n"
        response = await self.llm.chat_async(extract_prompt)
        # 提取所有 ("entity"...) 和 ("relationship"...)
        history = [
            {"role": "system", "content": self.llm.role},
            {"role": "user", "content": extract_prompt},
            {"role": "assistant", "content": response}
        ]

        # 3) 循环最多3次
        for i in range(3):
            # LOOP 判断是否继续
            if_loop_result = await self.llm.chat_async(
                loop_prompt,
                history=history
            )
            if_loop_result = if_loop_result.strip().lower()
            if "no" in if_loop_result:
                break
            # CONTINUE
            glean_result = await self.llm.chat_async(
                continue_prompt,
                history=history  # 如果 chat_async 支持传 messages 则直接传
            )
            response += glean_result
            history.append({"role": "user", "content": continue_prompt})
            history.append({"role": "assistant", "content": glean_result})

        # 1) 去掉所有 <think> ... </think>
        record = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)

        # 2) 去掉 |END|
        record = record.replace(completion_delimiter, "").strip()

        # 3) 按 RECORD 拆分
        chunks = record.split(record_delimiter)

        entities, relationships = [], []

        for chunk in chunks:
            line = chunk.strip()
            if not line:
                continue

            if line.startswith("(") and line.endswith(")"):
                line = line[1:-1]

            fields = [f.strip().strip('"').strip("'") for f in line.split(tuple_delimiter)]

            if not fields or len(fields) < 4:
                continue

            if fields[0].lower() == "entity":
                entities.append({
                    "name": fields[1],
                    "type": fields[2],
                    "description": fields[3]
                })
            elif fields[0].lower() == "relationship":
                relationships.append({
                    "source": fields[1],
                    "target": fields[2],
                    "description": fields[3],
                    "strength": fields[4]
                })
        return entities, relationships

    async def _process_single_doc(self, doc):
        """单文档处理"""
        current_chunk_id = doc.metadata.get("chunk_id")
        if not current_chunk_id:
            print(f"警告: 文档块缺少 'chunk_id' 元数据，将使用 'UNKNOWN_CHUNK_ID' 作为来源。")
            current_chunk_id = "UNKNOWN_CHUNK_ID"
        entities, relationships = await self._extract_graph_data(doc)
        # 给实体生成 embedding
        for e in entities:
            text = f"{e['name']} {e.get('description', '')}"
            e["embedding"] = await self.embedding.embed_one_async(text)

        # 关系同理
        for r in relationships:
            text = f"{r['source']} {r['target']} {r.get('description', '')}"
            r["embedding"] = await self.embedding.embed_one_async(text)

        nodes = [
            Node(
                id=e["name"],
                type=e["type"],
                properties={
                    "description": e.get("description", ""),
                    "embedding": e["embedding"],
                    "sources": [current_chunk_id]
                }
            )
            for e in entities
        ]
        node_map = {n.id: n for n in nodes}
        relations = [
            Relationship(
                source=node_map.get(r["source"], Node(id=r["source"])),
                target=node_map.get(r["target"], Node(id=r["target"])),
                type="RELATION",
                properties={
                    "description": r.get("description", ""),
                    "strength": r.get("strength", ""),
                    "embedding": r["embedding"],
                    "sources": [current_chunk_id]
                }
            )
            for r in relationships
        ]
        return GraphDocument(
            nodes=nodes,
            relationships=relations,
            source=doc
        )

    async def convert_to_graph_documents(self, documents):
        print(f"开始转换 {len(documents)} 个文档为知识图谱...")
        tasks = [
            self._process_single_doc(doc)
            for doc in documents
        ]
        results = await tqdm_asyncio.gather(*tasks)
        return results

# 测试部分
if __name__ == "__main__":
    import asyncio
    from llm_api import LlmApi
    from SystemConfig import SystemConfig
    async def main():
        # 初始化 LLM API
        sys = SystemConfig()
        llm_api = LlmApi(sys)

        # 初始化转换器
        transformer = GraphTransformer(llm_api)

        # 测试文档
        documents = [
            "TechCorp公司CEO张伟将于下周发布新产品，市场部预计销量将超过百万。",
            "上海是中国重要的经济中心，吸引了许多外国公司设立总部。"
        ]

        # 转换
        graph_docs = await transformer.convert_to_graph_documents(documents)

        # 输出结果
        for idx, graph_doc in enumerate(graph_docs):
            print(f"\n====== 文档 {idx + 1} ======")
            print("原文：", graph_doc.source)
            print("实体：")
            for node in graph_doc.nodes:
                print(f" - {node.id} ({node.type}): {node.properties}")
            print("关系：")
            for rel in graph_doc.relationships:
                print(f" - {rel.source.id} -> {rel.target.id}: {rel.properties}")
    asyncio.run(main())
