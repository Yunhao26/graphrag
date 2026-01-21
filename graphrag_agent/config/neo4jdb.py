import os
from typing import Any, Dict, Optional
import pandas as pd
from neo4j import GraphDatabase, Result
from langchain_neo4j import Neo4jGraph
from graphrag_agent.config.settings import NEO4J_CONFIG


class _DummyGraph:
    """Neo4j 不可用时的降级实现（保证服务能启动）。"""

    def __init__(self, reason: str = "") -> None:
        self.reason = reason or "Neo4j 不可用"

    def refresh_schema(self) -> None:
        return None

    def query(self, _query: str, _params: Optional[dict] = None):
        return []


class DBConnectionManager:
    """数据库连接管理器，实现单例模式"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DBConnectionManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        # 避免重复初始化
        if self._initialized:
            return
            
        # 从统一设置中获取连接信息
        self.neo4j_uri = NEO4J_CONFIG["uri"]
        self.neo4j_username = NEO4J_CONFIG["username"]
        self.neo4j_password = NEO4J_CONFIG["password"]
        self.max_pool_size = NEO4J_CONFIG["max_pool_size"]

        # 运行态标志：用于前端/服务端提示当前是否真的可用 Neo4j
        self.neo4j_available = False

        # 默认给一个可用的 graph 对象，避免 import 阶段直接崩溃
        self.driver = None
        self.graph = _DummyGraph("Neo4j 尚未初始化")

        # 允许通过环境变量强制禁用 Neo4j（便于本地先把服务/界面跑起来）
        if os.getenv("GRAPHRAG_DISABLE_NEO4J", "0").lower() in {"1", "true", "yes", "y", "on"}:
            self.graph = _DummyGraph("已通过 GRAPHRAG_DISABLE_NEO4J 禁用 Neo4j")
        elif not (self.neo4j_uri and self.neo4j_username and self.neo4j_password):
            self.graph = _DummyGraph("Neo4j 环境变量未配置（NEO4J_URI/USERNAME/PASSWORD）")
        else:
            # 初始化Neo4j驱动（通常不会立刻连库；真正连接发生在执行查询时）
            try:
                self.driver = GraphDatabase.driver(
                    self.neo4j_uri,
                    auth=(self.neo4j_username, self.neo4j_password),
                    max_connection_pool_size=self.max_pool_size,
                )
            except Exception as exc:  # noqa: BLE001
                self.driver = None
                self.graph = _DummyGraph(f"初始化 Neo4j driver 失败: {exc}")
            else:
                # 初始化LangChain Neo4j图实例（会 verify_connectivity；Neo4j 未启动会抛异常）
                try:
                    self.graph = Neo4jGraph(
                        url=self.neo4j_uri,
                        username=self.neo4j_username,
                        password=self.neo4j_password,
                        refresh_schema=NEO4J_CONFIG["refresh_schema"],
                    )
                    self.neo4j_available = True
                except Exception as exc:  # noqa: BLE001
                    # 启动阶段不要因为 Neo4j 不可用而崩溃，改为降级。
                    self.graph = _DummyGraph(f"无法连接 Neo4j，已降级为 DummyGraph: {exc}")
                    self.neo4j_available = False
        
        # 连接池配置
        self.session_pool = []
        
        # 标记为已初始化
        self._initialized = True
    
    def get_driver(self):
        """获取Neo4j驱动实例"""
        return self.driver
    
    def get_graph(self):
        """获取LangChain Neo4j图实例"""
        return self.graph
    
    def execute_query(self, cypher: str, params: Dict[str, Any] = {}) -> pd.DataFrame:
        """
        执行Cypher查询并返回结果
        
        参数:
            cypher: Cypher查询语句
            params: 查询参数
            
        返回:
            pd.DataFrame: 查询结果DataFrame
        """
        if self.driver is None:
            raise RuntimeError(
                "Neo4j driver 未初始化（None）。请确认 Neo4j 正在运行，且 NEO4J_URI/NEO4J_USERNAME/NEO4J_PASSWORD 配置正确。"
            )
        return self.driver.execute_query(
            cypher,
            parameters_=params,
            result_transformer_=Result.to_df
        )
    
    def get_session(self):
        """
        从连接池获取会话
        
        返回:
            neo4j.Session: Neo4j会话
        """
        if self.driver is None:
            raise RuntimeError(
                "Neo4j driver 未初始化（None），无法创建 session。请检查 Neo4j 连接配置与服务状态。"
            )
        if self.session_pool:
            # 从池中获取会话
            return self.session_pool.pop()
        else:
            # 创建新会话
            return self.driver.session()
    
    def release_session(self, session):
        """
        释放会话回连接池
        
        参数:
            session: Neo4j会话
        """
        if len(self.session_pool) < self.max_pool_size:
            self.session_pool.append(session)
        else:
            # 池已满，关闭会话
            session.close()
    
    def close(self):
        """关闭所有资源"""
        # 关闭所有池中的会话
        for session in self.session_pool:
            try:
                session.close()
            except:
                pass
        
        # 清空池
        self.session_pool = []
        
        # 关闭驱动
        if self.driver:
            self.driver.close()
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()


# 提供便捷的全局访问点
db_manager = DBConnectionManager()


def get_db_manager() -> DBConnectionManager:
    """获取数据库连接管理器实例"""
    return db_manager
