from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass
import pandas as pd
import anndata

@dataclass
class DecisionRecord:
    """决策记录"""
    timestamp: str
    decision: str
    reasoning: str
    data_input: Dict[str, Any]
    confidence: float

@dataclass 
class AnalysisRecord:
    """分析记录"""
    timestamp: str
    analysis_type: str
    input_data: Any
    output_data: Any
    interpretation: str
    figures_generated: List[str]

@dataclass
class CodeExecutionRecord:
    """代码执行记录"""
    timestamp: str
    code: str
    success: bool
    output: Any
    error_msg: Optional[str] = None
    retry_count: int = 0

class WorkflowState(TypedDict):
    # 数据状态
    raw_data: Optional[anndata.AnnData]
    processed_data: Optional[anndata.AnnData]
    current_step: str
    
    # QC和过滤状态
    qc_complete: bool
    qc_metrics: Dict[str, Any]
    filtering_thresholds: Dict[str, float]
    
    # 标准化状态
    normalization_complete: bool
    normalization_method: str
    
    # 高变基因状态
    hvg_complete: bool
    hvg_genes: List[str]
    hvg_analysis_results: Dict[str, Any]
    
    # 降维聚类状态
    dimensionality_reduction_complete: bool
    clustering_complete: bool
    cluster_labels: List[int]
    
    # Marker基因发现状态
    marker_genes: Dict[str, List[Dict]]
    literature_validation: Dict[str, Any]
    
    # Agent记录
    decision_records: List[DecisionRecord]
    analysis_records: List[AnalysisRecord]
    code_execution_records: List[CodeExecutionRecord]
    
    # 图表和报告
    figures_generated: List[str]
    report_sections: Dict[str, str]
    
    # 错误处理
    errors: List[str]
    current_retry_count: int
    max_retries: int
    
    # 配置
    config: Dict[str, Any]