from typing import List
from langchain_neo4j import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from SystemConfig import SystemConfig

class DatabaseManager:
    """数据库管理类"""

    def __init__(self, config: SystemConfig, llm_api):
        self.config = config
        self.graph = Neo4jGraph(**config.neo4j())
        # ✅ 使用异步版 embedding
        self.embeddings = llm_api

        self.vector_index = None
        self.async_vector_index = None

        self._setup_database()

    def _setup_database(self):
        """设置数据库索引"""
        try:
            self.graph.query(
                "CREATE FULLTEXT INDEX entity IF NOT EXISTS FOR (e:__Entity__) ON EACH [e.id]"
            )

            index_query = """
            CREATE VECTOR INDEX vector_index IF NOT EXISTS
            FOR (d:Document) ON (d.embedding)
            OPTIONS {indexConfig: {
                `vector.dimensions`: 1024,
                `vector.similarity_function`: 'cosine'
            }}
            """
            self.graph.query(index_query)

            self.graph.query(
                "CREATE CONSTRAINT file_record_unique IF NOT EXISTS FOR (f:FileRecord) REQUIRE (f.file_path, f.file_hash) IS UNIQUE"
            )

            print("数据库索引设置完成")

        except Exception as e:
            print(f"数据库设置警告: {e}")

    def get_vector_index(self):
        if self.vector_index is None:
            self.vector_index = Neo4jVector.from_existing_graph(
                embedding=self.embeddings,  # ✅ 直接就是 llm_api
                search_type="vector",
                node_label="Document",
                text_node_properties=["text"],
                embedding_node_property="embedding",
                **self.config.neo4j()
            )
        return self.vector_index

    async def similarity_search(self, query, **kwargs):
        query_vector = await self.embeddings.embed_one_async(query)
        return self.get_vector_index().similarity_search_by_vector(query_vector, **kwargs)

    def check_file_exists(self, file_path: str, file_hash: str) -> bool:
        """检查文件是否已存在于数据库中"""
        try:
            result = self.graph.query(
                """
                MATCH (f:FileRecord) 
                WHERE f.file_path = $file_path AND f.file_hash = $file_hash 
                RETURN f LIMIT 1
                """,
                {"file_path": file_path, "file_hash": file_hash}
            )
            return len(result) > 0
        except Exception as e:
            print(f"检查文件存在性时出错: {e}")
            return False

    def add_file_record(self, file_path: str, file_hash: str):
        """添加文件记录"""
        try:
            self.graph.query(
                """
                MERGE (f:FileRecord {file_path: $file_path})
                SET f.file_hash = $file_hash, 
                    f.updated_at = datetime(),
                    f.created_at = COALESCE(f.created_at, datetime())
                """,
                {"file_path": file_path, "file_hash": file_hash}
            )
        except Exception as e:
            print(f"添加文件记录时出错: {e}")

    def remove_old_file_data(self, file_path: str):
        """删除旧的文件数据"""
        try:
            self.graph.query(
                """
                MATCH (d:Document) 
                WHERE d.source = $file_path
                DETACH DELETE d
                """,
                {"file_path": file_path}
            )
            print(f"已删除文件 {file_path} 的旧数据")
        except Exception as e:
            print(f"删除旧文件数据时出错: {e}")

    def remove_file_record(self, file_path: str):
        """删除文件记录"""
        try:
            self.remove_old_file_data(file_path)
            self.graph.query(
                """
                MATCH (f:FileRecord {file_path: $file_path})
                DETACH DELETE f
                """,
                {"file_path": file_path}
            )
            print(f"已删除文件记录: {file_path}")
        except Exception as e:
            print(f"删除文件记录时出错: {e}")

    def get_all_file_records(self) -> List[str]:
        """获取所有文件记录"""
        try:
            result = self.graph.query(
                """
                MATCH (f:FileRecord)
                RETURN f.file_path AS file_path
                """
            )
            file_paths = [record["file_path"] for record in result]
            print(f"获取到 {len(file_paths)} 条文件记录")
            return file_paths
        except Exception as e:
            print(f"获取文件记录时出错: {e}")
            return []

# 测试部分
if __name__ == "__main__":
    import asyncio
    from llm_api import LlmApi

    async def main():
        # ====== 初始化真实配置 ======
        sys = SystemConfig()
        llm_api = LlmApi(sys)

        # ====== 测试 DatabaseManager + AsyncNeo4jVector ======
        print("\n=== 测试 DatabaseManager 和 AsyncNeo4jVector ===")
        dbm = DatabaseManager(sys, llm_api)

        vector_index = dbm.get_vector_index()

        # 尝试跑一次异步 similarity_search
        result = vector_index.similarity_search("测试查询")
        print("similarity_search result:", result)

        # 跑一次文件记录相关（可选）
        exists = dbm.check_file_exists("/tmp/test.txt", "abc123")
        print("check_file_exists:", exists)

        dbm.add_file_record("/tmp/test.txt", "abc123")
        all_files = dbm.get_all_file_records()
        print("get_all_file_records:", all_files)
        dbm.remove_old_file_data("/tmp/test.txt")
        all_files = dbm.get_all_file_records()
        print("get_all_file_records:", all_files)
        dbm.remove_file_record("/tmp/test.txt")
        all_files = dbm.get_all_file_records()
        print("get_all_file_records:", all_files)
#todo 没有检查向量生成内容是否正确
    asyncio.run(main())