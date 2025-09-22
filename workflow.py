from langgraph.graph import StateGraph, END
# from langgraph.prebuilt import ToolNode
# from typing import Dict, Any
import yaml
import os
from states import WorkflowState
from agents import DecisionMakerAgent, ReporterAgent, CodeExpertAgent, BioinformaticsExpertAgent
from tools import DataProcessingTool, HVGAnalysisTool, ClusteringTool, MarkerGeneTool, LiteratureSearchTool, ValidationTool

class MarkerGeneWorkflow:
    """Marker基因发现工作流"""
    
    def __init__(self, config_path: str = "config.yaml"):
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化agents
        self.decision_maker = DecisionMakerAgent(self.config)
        self.reporter = ReporterAgent(self.config)
        self.code_expert = CodeExpertAgent(self.config)
        self.bio_expert = BioinformaticsExpertAgent(self.config)
        
        # 初始化tools
        self.data_tool = DataProcessingTool(self.config)
        self.hvg_tool = HVGAnalysisTool(self.config)
        self.clustering_tool = ClusteringTool(self.config)
        self.marker_tool = MarkerGeneTool(self.config)
        
        try:
            self.literature_tool = LiteratureSearchTool(self.config)
            if not self.literature_tool.use_serpapi:
                print("⚠️ Using PubMed API for literature search")
        except Exception as e:
            print(f"⚠️ Literature search not available, using mock data: {e}")
            from tools import MockLiteratureSearchTool
            self.literature_tool = MockLiteratureSearchTool(self.config)
        
        self.validation_tool = ValidationTool(self.config)
        
        # 构建工作流图
        self.graph = self._build_workflow_graph()
    
    def _build_workflow_graph(self) -> StateGraph:
        """构建工作流图"""
        
        workflow = StateGraph(WorkflowState)
        
        # 添加节点
        workflow.add_node("load_data", self._load_data_node)
        workflow.add_node("quality_control", self._quality_control_node)
        workflow.add_node("data_filtering", self._data_filtering_node)
        workflow.add_node("normalization", self._normalization_node)
        workflow.add_node("hvg_analysis", self._hvg_analysis_node)
        workflow.add_node("clustering", self._clustering_node)
        workflow.add_node("marker_discovery", self._marker_discovery_node)
        workflow.add_node("literature_search", self._literature_search_node)
        workflow.add_node("validation", self._validation_node)
        workflow.add_node("final_report", self._final_report_node)
        
        # 设置工作流路径
        workflow.set_entry_point("load_data")
        workflow.add_edge("load_data", "quality_control")
        workflow.add_edge("quality_control", "data_filtering")
        workflow.add_edge("data_filtering", "normalization")
        workflow.add_edge("normalization", "hvg_analysis")
        workflow.add_edge("hvg_analysis", "clustering")
        workflow.add_edge("clustering", "marker_discovery")
        workflow.add_edge("marker_discovery", "literature_search")
        workflow.add_edge("literature_search", "validation")
        workflow.add_edge("validation", "final_report")
        workflow.add_edge("final_report", END)
        
        return workflow.compile()
    
    def _load_data_node(self, state: WorkflowState) -> WorkflowState:
        """数据加载节点"""
        try:
            print("🔄 Loading data...")
            
            # 加载数据
            data_path = "data/pbmc3k.h5ad"
            adata = self.data_tool.load_data(data_path)
            
            if adata is None:
                raise ValueError("Failed to load data")
            
            state["raw_data"] = adata
            state["processed_data"] = adata.copy()
            state["current_step"] = "data_loaded"
            
            print(f"✅ Data loaded: {adata.n_obs} cells, {adata.n_vars} genes")
            
        except Exception as e:
            state["errors"].append(f"Data loading failed: {str(e)}")
            print(f"❌ Data loading failed: {str(e)}")
            # 设置一个空状态，让后续节点能够检测到错误
            state["raw_data"] = None
            state["processed_data"] = None
        
        return state
    
    def _quality_control_node(self, state: WorkflowState) -> WorkflowState:
        """质量控制节点"""
        try:
            print("🔄 Performing quality control...")
            
            # 检查数据是否存在
            if state["processed_data"] is None:
                raise ValueError("No data available for quality control")
            
            # 计算QC指标
            qc_metrics = self.data_tool.calculate_qc_metrics(state["processed_data"])
            state["qc_metrics"] = qc_metrics
            
            # 生成QC图表
            qc_figures = self.code_expert.generate_qc_plots(state)
            
            # 生信专家分析QC结果
            qc_analysis = self.bio_expert.analyze_qc_results(state, qc_figures)
            
            # 决策者决定过滤阈值
            filtering_thresholds = self.decision_maker.make_qc_decision(state, qc_metrics)
            state["filtering_thresholds"] = filtering_thresholds
            state["qc_complete"] = True
            state["current_step"] = "qc_complete"
            
            print(f"✅ QC complete. Thresholds: {filtering_thresholds}")
            
        except Exception as e:
            state["errors"].append(f"Quality control failed: {str(e)}")
            print(f"❌ Quality control failed: {str(e)}")
            # 设置默认阈值
            state["filtering_thresholds"] = self.config['data_processing']['qc_params']
            
        return state
    
    def _data_filtering_node(self, state: WorkflowState) -> WorkflowState:
        """数据过滤节点"""
        try:
            print("🔄 Filtering data...")
            
            # 应用过滤阈值
            filtered_data = self.data_tool.filter_data(
                state["processed_data"], 
                state["filtering_thresholds"]
            )
            
            state["processed_data"] = filtered_data
            state["current_step"] = "data_filtered"
            
            print(f"✅ Data filtered: {filtered_data.n_obs} cells, {filtered_data.n_vars} genes")
            
        except Exception as e:
            state["errors"].append(f"Data filtering failed: {str(e)}")
            print(f"❌ Data filtering failed: {str(e)}")
        
        return state
    
    def _normalization_node(self, state: WorkflowState) -> WorkflowState:
        """数据标准化节点"""
        try:
            print("🔄 Normalizing data...")
            
            # 标准化数据
            normalized_data = self.data_tool.normalize_data(state["processed_data"])
            
            state["processed_data"] = normalized_data
            state["normalization_complete"] = True
            state["normalization_method"] = "log_normalization"
            state["current_step"] = "data_normalized"
            
            print("✅ Data normalization complete")
            
        except Exception as e:
            state["errors"].append(f"Data normalization failed: {str(e)}")
            print(f"❌ Data normalization failed: {str(e)}")
        
        return state
    
    def _hvg_analysis_node(self, state: WorkflowState) -> WorkflowState:
        """高变基因分析节点"""
        try:
            print("🔄 Analyzing highly variable genes...")
            
            max_iterations = 3
            iteration = 0
            hvg_accepted = False
            
            while iteration < max_iterations and not hvg_accepted:
                print(f"   HVG iteration {iteration + 1}")
                
                # 识别高变基因
                adata_hvg, hvg_stats = self.hvg_tool.identify_hvg(state["processed_data"])
                
                # 生成HVG图表
                hvg_figures = self.code_expert.generate_hvg_plots(state, hvg_stats)
                
                # 生信专家分析HVG结果
                hvg_analysis = self.bio_expert.analyze_hvg_results(state, hvg_stats, hvg_figures)
                
                # 决策者决定是否接受HVG选择
                hvg_decision = self.decision_maker.decide_hvg_selection(state, hvg_analysis)
                
                if hvg_decision["decision"] == "accept":
                    hvg_accepted = True
                    state["processed_data"] = adata_hvg
                    state["hvg_complete"] = True
                    state["hvg_genes"] = adata_hvg.var[adata_hvg.var.highly_variable].index.tolist()
                    state["hvg_analysis_results"] = hvg_stats
                    state["current_step"] = "hvg_complete"
                    
                    print(f"✅ HVG analysis complete: {hvg_stats['n_highly_variable']} genes selected")
                    
                elif hvg_decision["decision"] == "modify":
                    # 修改参数重新分析
                    if "new_parameters" in hvg_decision:
                        for key, value in hvg_decision["new_parameters"].items():
                            if key in self.config['data_processing']['highly_variable_genes']:
                                self.config['data_processing']['highly_variable_genes'][key] = value
                    iteration += 1
                    
                else:  # reject
                    iteration += 1
            
            if not hvg_accepted:
                # 如果多次迭代后仍未接受，使用最后一次结果
                state["processed_data"] = adata_hvg
                state["hvg_complete"] = True
                state["hvg_genes"] = adata_hvg.var[adata_hvg.var.highly_variable].index.tolist()
                state["hvg_analysis_results"] = hvg_stats
                print("⚠️ HVG analysis completed with default parameters after max iterations")
            
        except Exception as e:
            state["errors"].append(f"HVG analysis failed: {str(e)}")
            print(f"❌ HVG analysis failed: {str(e)}")
        
        return state
    
    def _clustering_node(self, state: WorkflowState) -> WorkflowState:
        """聚类分析节点"""
        try:
            print("🔄 Performing clustering analysis...")
            
            # 执行聚类
            clustered_data = self.clustering_tool.perform_clustering(state["processed_data"])
            
            # 生成聚类图表
            clustering_figures = self.code_expert.generate_clustering_plots(state)
            
            # 生信专家分析聚类结果
            clustering_analysis = self.bio_expert.analyze_clustering_results(state, clustering_figures)
            
            state["processed_data"] = clustered_data
            state["clustering_complete"] = True
            state["cluster_labels"] = clustered_data.obs['leiden'].tolist()
            state["dimensionality_reduction_complete"] = True
            state["current_step"] = "clustering_complete"
            
            n_clusters = len(clustered_data.obs['leiden'].unique())
            print(f"✅ Clustering complete: {n_clusters} clusters identified")
            
        except Exception as e:
            state["errors"].append(f"Clustering failed: {str(e)}")
            print(f"❌ Clustering failed: {str(e)}")
        
        return state
    
    def _marker_discovery_node(self, state: WorkflowState) -> WorkflowState:
        """Marker基因发现节点"""
        try:
            print("🔄 Discovering marker genes...")

            # 检查聚类结果
            if state["processed_data"] is None or 'leiden' not in state["processed_data"].obs.columns:
                raise ValueError("No clustering results found. Please run clustering first.")

            # 发现marker基因
            marker_results = self.marker_tool.find_marker_genes(state["processed_data"])

            # 生成marker基因图表
            marker_figures = self.code_expert.generate_marker_plots(state, marker_results)

            # 生信专家分析marker基因
            marker_analysis = self.bio_expert.analyze_marker_genes(
                state, marker_results, marker_figures
            )

            state["marker_genes"] = marker_results["marker_genes"]
            state["current_step"] = "marker_discovery_complete"

            total_markers = sum(len(markers) for markers in marker_results["marker_genes"].values())
            print(f"✅ Marker discovery complete: {total_markers} total markers found")

        except Exception as e:
            state["errors"].append(f"Marker discovery failed: {str(e)}")
            print(f"❌ Marker discovery failed: {str(e)}")

        return state
    
    def _literature_search_node(self, state: WorkflowState) -> WorkflowState:
        """文献搜索节点"""
        try:
            print("🔄 Searching literature for marker validation...")
            
            # 批量搜索marker基因文献
            literature_results = self.literature_tool.batch_search_markers(state["marker_genes"])
            
            state["literature_validation"] = literature_results
            state["current_step"] = "literature_search_complete"
            
            print("✅ Literature search complete")
            
        except Exception as e:
            state["errors"].append(f"Literature search failed: {str(e)}")
            print(f"❌ Literature search failed: {str(e)}")
            # 如果文献搜索失败，继续执行但记录错误
            state["literature_validation"] = {}
        
        return state
    
    def _validation_node(self, state: WorkflowState) -> WorkflowState:
        """验证节点"""
        try:
            print("🔄 Validating marker genes...")
            
            # 基于文献证据验证marker基因
            validation_results = self.validation_tool.validate_markers_with_literature(
                state["marker_genes"], 
                state.get("literature_validation", {})
            )
            
            # 决策者进行最终验证
            final_validation = self.decision_maker.validate_marker_genes(
                state, 
                state["marker_genes"], 
                state.get("literature_validation", {})
            )
            
            state["validation_results"] = validation_results
            state["final_validation"] = final_validation
            state["current_step"] = "validation_complete"
            
            print("✅ Marker validation complete")
            
        except Exception as e:
            state["errors"].append(f"Marker validation failed: {str(e)}")
            print(f"❌ Marker validation failed: {str(e)}")
        
        return state
    
    def _final_report_node(self, state: WorkflowState) -> WorkflowState:
        """最终报告节点"""
        try:
            print("🔄 Generating final report...")
            
            # 为每个候选基因生成详细报告
            candidate_reports = {}
            for cluster, markers in state["marker_genes"].items():
                cluster_reports = {}
                for marker in markers[:3]:  # 只为前3个marker生成详细报告
                    gene_report = self.reporter.generate_candidate_gene_report(
                        state, marker["gene"], cluster, marker
                    )
                    cluster_reports[marker["gene"]] = gene_report
                candidate_reports[cluster] = cluster_reports
            
            state["candidate_reports"] = candidate_reports
            
            # 生成最终综合报告
            final_report = self.reporter.generate_final_report(state)
            
            state["final_report"] = final_report
            state["current_step"] = "complete"
            
            print("✅ Final report generated successfully")
            
        except Exception as e:
            state["errors"].append(f"Report generation failed: {str(e)}")
            print(f"❌ Report generation failed: {str(e)}")
        
        return state
    
    def run(self, data_path: str = "data/pbmc3k.h5ad") -> WorkflowState:
        """运行完整的工作流"""
        
        # 创建输出目录
        os.makedirs(self.config["output"]["figures_dir"], exist_ok=True)
        os.makedirs(self.config["output"]["reports_dir"], exist_ok=True)
        os.makedirs(self.config["output"]["temp_dir"], exist_ok=True)
        
        # 初始化状态
        initial_state = WorkflowState(
            raw_data=None,
            processed_data=None,
            current_step="initialized",
            qc_complete=False,
            qc_metrics={},
            filtering_thresholds={},
            normalization_complete=False,
            normalization_method="",
            hvg_complete=False,
            hvg_genes=[],
            hvg_analysis_results={},
            dimensionality_reduction_complete=False,
            clustering_complete=False,
            cluster_labels=[],
            marker_genes={},
            literature_validation={},
            decision_records=[],
            analysis_records=[],
            code_execution_records=[],
            figures_generated=[],
            report_sections={},
            errors=[],
            current_retry_count=0,
            max_retries=3,
            config=self.config
        )
        
        print("🚀 Starting Marker Gene Discovery Workflow")
        print("=" * 50)
        
        # 执行工作流
        final_state = self.graph.invoke(initial_state)
        
        print("\n" + "=" * 50)
        print("🎉 Workflow completed!")
        
        # 输出摘要
        if final_state["errors"]:
            print("⚠️ Errors encountered:")
            for error in final_state["errors"]:
                print(f"   - {error}")
        
        if final_state.get("marker_genes"):
            print(f"📊 Results Summary:")
            print(f"   - Clusters analyzed: {len(final_state['marker_genes'])}")
            total_markers = sum(len(markers) for markers in final_state['marker_genes'].values())
            print(f"   - Total markers found: {total_markers}")
            print(f"   - Figures generated: {len(final_state['figures_generated'])}")
            print(f"   - Decision records: {len(final_state['decision_records'])}")
        
        return final_state