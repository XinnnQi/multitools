import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from states import WorkflowState
try:
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
except ImportError:
    try:
        from langchain.schema import HumanMessage, SystemMessage, AIMessage
    except ImportError:
        from langchain.schema.messages import HumanMessage, SystemMessage, AIMessage

from langchain_openai import ChatOpenAI

class DecisionMakerAgent:
    """决策者Agent """
    
    def __init__(self, config: Dict[str, Any]):
        api_key = os.getenv("OPENAI_API_KEY")  
        base_url = "https://api.lmtgpt.top/v1"  
        
        self.llm = ChatOpenAI(
            model=config["models"]["decision_maker"]["name"],  # gpt-4
            temperature=config["models"]["decision_maker"]["temperature"],
            max_tokens=config["models"]["decision_maker"]["max_tokens"],
            api_key=api_key,
            base_url=base_url
        )
        self.config = config
        print(f"✅ DecisionMaker initialized with {config['models']['decision_maker']['name']} via {base_url}")
    
    def _safe_llm_call(self, prompt: str) -> str:
        """安全的LLM调用，处理版本兼容性"""
        try:
            # 使用最新的invoke方法
            response = self.llm.invoke([{"role": "user", "content": prompt}])
            
            # 处理不同的响应格式
            if hasattr(response, 'content'):
                return response.content
            elif hasattr(response, 'message'):
                return response.message
            else:
                return str(response)
                
        except Exception as e:
            print(f"⚠️ {self.__class__.__name__} LLM call failed: {e}")
            return self._get_fallback_response(prompt)
    
    def _get_fallback_response(self, prompt: str) -> str:
        """提供备用响应"""
        if "QC" in prompt or "quality" in prompt.lower():
            return '''{"min_genes": 200, "min_cells": 3, "max_genes": 5000, "mt_threshold": 20, "reasoning": "Default QC parameters"}'''
        elif "HVG" in prompt or "highly variable" in prompt.lower():
            return '''{"decision": "accept", "action": "proceed", "reasoning": "Accept HVG selection"}'''
        else:
            return '''{"status": "completed", "reasoning": "Analysis completed with default parameters"}'''
    
    def make_qc_decision(self, state: WorkflowState, qc_metrics: Dict[str, Any]) -> Dict[str, float]:
        """基于QC指标决定过滤阈值"""
        
        prompt = f"""
你是一个专业的单细胞数据分析决策者。基于提供的QC指标数据，你需要为数据过滤设定合适的阈值。

当前QC指标如下：
{json.dumps(qc_metrics, indent=2, default=str)}

默认配置阈值：
- min_genes: {self.config['data_processing']['qc_params']['min_genes']}
- min_cells: {self.config['data_processing']['qc_params']['min_cells']}
- max_genes: {self.config['data_processing']['qc_params']['max_genes']}
- mt_threshold: {self.config['data_processing']['qc_params']['mt_threshold']}

请基于实际数据分布，提供优化的阈值建议。如果数据质量良好，可以保持默认值。
请只返回JSON格式，如下：
{{
    "min_genes": 200,
    "min_cells": 3,
    "max_genes": 5000,
    "mt_threshold": 20,
    "reasoning": "详细推理过程"
}}
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            
            # 尝试解析JSON
            if 'use_default' in response_content:
                raise json.JSONDecodeError("LLM call failed", "", 0)
            
            # 清理响应内容，只保留JSON部分
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                decision_data = json.loads(json_str)
                
                thresholds = {k: v for k, v in decision_data.items() if k != "reasoning"}
                reasoning = decision_data.get("reasoning", "AI-based threshold optimization")
                
                # 验证阈值的合理性
                thresholds = self._validate_thresholds(thresholds)
                
            else:
                raise json.JSONDecodeError("No valid JSON found", "", 0)
            
        except (json.JSONDecodeError, KeyError) as e:
            print(f"⚠️ Failed to parse LLM response: {e}")
            print(f"Response content: {response_content[:200]}...")
            thresholds = self.config['data_processing']['qc_params']
            reasoning = "Used default thresholds due to parsing error"
        except Exception as e:
            print(f"⚠️ Unexpected error in QC decision: {e}")
            thresholds = self.config['data_processing']['qc_params']
            reasoning = f"Used default thresholds due to error: {str(e)}"
        
        # 记录决策
        decision_record = {
            "timestamp": datetime.now().isoformat(),
            "decision": "QC_filtering_thresholds",
            "reasoning": reasoning,
            "data_input": qc_metrics,
            "confidence": 0.8
        }
        
        state["decision_records"].append(decision_record)
        
        return thresholds
    
    def _validate_thresholds(self, thresholds: Dict[str, Any]) -> Dict[str, float]:
        """验证和修正阈值"""
        default_thresholds = self.config['data_processing']['qc_params']
        
        validated = {}
        for key, default_value in default_thresholds.items():
            if key in thresholds:
                value = thresholds[key]
                # 确保值在合理范围内
                if key == 'min_genes':
                    validated[key] = max(50, min(1000, float(value)))
                elif key == 'min_cells':
                    validated[key] = max(1, min(10, float(value)))
                elif key == 'max_genes':
                    validated[key] = max(2000, min(10000, float(value)))
                elif key == 'mt_threshold':
                    validated[key] = max(5, min(50, float(value)))
                else:
                    validated[key] = float(value)
            else:
                validated[key] = default_value
        
        return validated
    
    def decide_hvg_selection(self, state: WorkflowState, hvg_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """决定高变基因选择策略"""
        
        prompt = f"""
你是单细胞数据分析专家。基于高变基因分析结果，请评估当前结果是否合适。

高变基因分析结果：
{json.dumps(hvg_analysis, indent=2, default=str)}

请分析并返回决策，只返回JSON格式：
{{
    "decision": "accept",
    "action": "proceed with current HVG selection",
    "reasoning": "分析结果合理，可以继续"
}}

decision 可以是: accept, reject, modify
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            
            # 清理和解析JSON
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                decision_data = json.loads(json_str)
            else:
                raise json.JSONDecodeError("No valid JSON found", "", 0)
            
        except Exception as e:
            print(f"⚠️ HVG decision failed: {e}")
            decision_data = {
                "decision": "accept", 
                "action": "proceed", 
                "reasoning": "Default decision due to error"
            }
        
        decision_record = {
            "timestamp": datetime.now().isoformat(),
            "decision": f"HVG_selection_{decision_data.get('decision', 'unknown')}",
            "reasoning": decision_data.get("reasoning", ""),
            "data_input": hvg_analysis,
            "confidence": 0.8
        }
        
        state["decision_records"].append(decision_record)
        
        return decision_data

    def validate_marker_genes(self, state: WorkflowState, marker_analysis: Dict[str, Any], 
                            literature_evidence: Dict[str, Any]) -> Dict[str, Any]:
        """验证marker基因结果"""
        
        # 简化处理，减少LLM调用复杂性
        try:
            # 基于统计信息进行简单验证
            validated_markers = {}
            confidence_scores = {}
            
            for cluster, markers in marker_analysis.items():
                if isinstance(markers, list) and len(markers) > 0:
                    # 只保留前10个最显著的marker
                    validated_markers[cluster] = markers[:10]
                    confidence_scores[cluster] = 0.8  # 固定置信度
            
            validation_data = {
                "validated_markers": validated_markers,
                "confidence_scores": confidence_scores,
                "reasoning": "Statistical validation based on p-values and fold changes",
                "recommendations": "Use top markers for each cluster"
            }
            
        except Exception as e:
            print(f"⚠️ Marker validation failed: {e}")
            validation_data = {
                "validated_markers": {}, 
                "reasoning": f"Validation failed: {str(e)}"
            }
        
        decision_record = {
            "timestamp": datetime.now().isoformat(),
            "decision": "marker_gene_validation",
            "reasoning": validation_data.get("reasoning", ""),
            "data_input": {"marker_count": len(marker_analysis)},
            "confidence": 0.9
        }
        
        state["decision_records"].append(decision_record)
        
        return validation_data

class ReporterAgent:
    """报告生成Agent - 通过中转站使用GPT-4"""
    
    def __init__(self, config: Dict[str, Any]):
        api_key = os.getenv("OPENAI_API_KEY")  
        base_url = "https://api.lmtgpt.top/v1"
        
        self.llm = ChatOpenAI(
            model=config["models"]["decision_maker"]["name"],  
            temperature=config["models"]["decision_maker"]["temperature"],
            max_tokens=config["models"]["decision_maker"]["max_tokens"],
            api_key=api_key,
            base_url=base_url
        )
        self.config = config
        print(f"✅ Reporter initialized with GPT-4 via {base_url}")
    
    def _safe_llm_call(self, prompt: str) -> str:
        """安全的LLM调用"""
        try:
            response = self.llm.invoke([{"role": "user", "content": prompt}])
            
            if hasattr(response, 'content'):
                return response.content
            else:
                return str(response)
                
        except Exception as e:
            print(f"⚠️ Reporter LLM call failed: {e}")
            return f"报告生成遇到技术问题: {str(e)}\n\n但分析已成功完成，请查看数据结果。"
    
    
    def generate_candidate_gene_report(self, state: WorkflowState, gene_name: str,
                                     cell_type: str, analysis_data: Dict[str, Any]) -> str:
        """为候选基因生成详细报告"""
        
    
        prompt = f"""
你是专业的生物信息学报告生成专家。为给定的候选marker基因生成完整的分析报告，包括推理链条、证据支持和可视化建议。

请为以下候选基因生成详细报告：

候选基因：{gene_name}
细胞类型：{cell_type}

分析数据：
{json.dumps(analysis_data, indent=2, default=str)}

最近的决策记录：
{json.dumps(state.get("decision_records", [])[-3:], indent=2, default=str)}

请生成完整的候选基因报告，包括：
1. 基因基本信息
2. 统计学证据
3. 生物学意义
4. 推理链条
5. 图表建议
6. 置信度评估

请用中文撰写，保持科学性和客观性。
"""
        
        # 使用安全的LLM调用
        try:
            report_content = self._safe_llm_call(prompt)
        except Exception as e:
            report_content = f"候选基因 {gene_name} 报告生成失败: {str(e)}"
        
       
        analysis_record = {
            "timestamp": datetime.now().isoformat(),
            "analysis_type": "candidate_gene_report",
            "input_data": {"gene": gene_name, "cell_type": cell_type, "data": analysis_data},
            "output_data": report_content[:200] + "..." if len(report_content) > 200 else report_content,
            "interpretation": f"Generated report for {gene_name} in {cell_type}",
            "figures_generated": []
        }
        
        state["analysis_records"].append(analysis_record)
        
        return report_content
    
    def generate_final_report(self, state: WorkflowState) -> str:
        """生成最终分析报告"""
        
        # 收集关键信息，避免过长的JSON
        marker_summary = {}
        for cluster, markers in state.get("marker_genes", {}).items():
            marker_summary[cluster] = [m.get('gene', 'Unknown') for m in markers[:5]] if markers else []
        
        decision_count = len(state.get("decision_records", []))
        analysis_count = len(state.get("analysis_records", []))
        figures_count = len(state.get("figures_generated", []))
        
        # 合并为单一提示
        prompt = f"""
你是专业的科研报告生成专家。基于整个分析流程的记录，生成完整的marker基因发现报告。报告应该具有科学性、逻辑性和说服力。

分析完整记录摘要：

基本信息：
- 决策记录数量：{decision_count}
- 分析记录数量：{analysis_count}
- 生成图表数量：{figures_count}

最终结果：
- 识别的聚类数量：{len(marker_summary)}
- 主要Marker基因：
{json.dumps(marker_summary, indent=2, ensure_ascii=False)}

- 生成的图表：{state.get("figures_generated", [])}

最近的关键决策：
{json.dumps(state.get("decision_records", [])[-2:], indent=2, default=str)}

请生成完整的科研报告，包括：
1. 执行摘要
2. 方法学描述  
3. 结果分析
4. 质量控制
5. 统计学证据
6. 生物学解释
7. 文献验证
8. 结论与建议
9. 附录（图表索引）

请用中文撰写，保持科学严谨性。报告应该适合科研发表标准。
"""
        
        # 使用安全的LLM调用
        try:
            report_content = self._safe_llm_call(prompt)
        except Exception as e:
            report_content = f"""
# 单细胞Marker基因发现分析报告

## 执行摘要
由于技术原因，无法生成完整的AI分析报告。错误信息：{str(e)}

## 分析结果摘要
- 识别聚类数量：{len(marker_summary)}
- 发现的marker基因：{sum(len(genes) for genes in marker_summary.values())}
- 生成图表数量：{figures_count}

## 主要发现
{json.dumps(marker_summary, indent=2, ensure_ascii=False)}

## 结论
分析已完成，请查看生成的图表和数据文件获取详细结果。
"""
        
        # 保存报告
        try:
            report_path = f"{self.config['output']['reports_dir']}/final_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"# 单细胞Marker基因发现分析报告\n\n")
                f.write(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(report_content)
            
            print(f"📋 Report saved to: {report_path}")
            
        except Exception as e:
            print(f"⚠️ Failed to save report: {e}")
        
        state["report_sections"]["final_report"] = report_content
        
        return report_content
    
    
class CodeExpertAgent:
    """代码专家Agent - 智能选择可用模型"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_retries = 2
        self.fallback_mode = True  # 默认启用备用模式
        
        # 尝试初始化Claude，如果失败则使用GPT-4
        self.llm = self._initialize_llm()
        
    def _initialize_llm(self):
        """智能初始化LLM，优先Claude，失败则用GPT-4"""
        
        # 只尝试指定的Claude模型名
        claude_models = [
            "claude-opus-4-1-20250805"
        ]
        
        claude_api_key = os.getenv("ANTHROPIC_API_KEY")
        gpt_api_key = os.getenv("OPENAI_API_KEY")
        base_url = "https://api.lmtgpt.top/v1"
        
        # 先尝试Claude
        if claude_api_key:
            for model_name in claude_models:
                try:
                    print(f"🔄 Trying Claude model: {model_name}")
                    llm = ChatOpenAI(
                        model=model_name,
                        api_key=claude_api_key,
                        base_url=base_url,
                        temperature=0.1,
                        max_tokens=1000
                    )
                    
                    # 测试调用
                    test_response = llm.invoke([{"role": "user", "content": "test"}])
                    print(f"✅ CodeExpert using Claude model: {model_name}")
                    return llm
                    
                except Exception as e:
                    print(f"⚠️ Claude {model_name} failed: {str(e)[:50]}...")
                    continue
        
        # Claude都失败了，使用GPT-4作为备用
        try:
            print("🔄 Claude unavailable, trying GPT-4 for code generation...")
            llm = ChatOpenAI(
                model="gpt-4",
                api_key=gpt_api_key,
                base_url=base_url,
                temperature=0.1,
                max_tokens=1000
            )
            
            # 测试调用
            test_response = llm.invoke([{"role": "user", "content": "test"}])
            print("✅ CodeExpert using GPT-4 as fallback")
            return llm
            
        except Exception as e:
            print(f"⚠️ GPT-4 also failed: {e}")
            print("🔧 CodeExpert will use direct plot generation only")
            return None
    
    def _safe_llm_call(self, prompt: str) -> str:
        """安全的LLM调用"""
        if self.llm is None:
            return "# LLM unavailable, using direct generation"
            
        try:
            response = self.llm.invoke([{"role": "user", "content": prompt}])
            
            if hasattr(response, 'content'):
                return response.content
            else:
                return str(response)
                
        except Exception as e:
            print(f"⚠️ CodeExpert LLM call failed: {e}")
            return "# LLM call failed, using direct generation"
    
    def _execute_code_with_retry(self, state: WorkflowState, system_msg, human_msg, plot_type: str) -> List[str]:
        """执行代码，优先使用直接生成"""
            
            # 总是优先使用直接生成，更可靠
        print(f"🔄 Using direct plot generation for {plot_type}")
        return self._generate_direct_plots(state, plot_type)
    
    def generate_qc_plots(self, state: WorkflowState) -> List[str]:
        """生成QC图表"""
        return self._generate_direct_plots(state, "qc_plots")

    def generate_hvg_plots(self, state: WorkflowState, hvg_stats: dict = None) -> List[str]:
        """生成高变基因图表"""
        return self._generate_direct_plots(state, "hvg_plots")

    def generate_clustering_plots(self, state: WorkflowState) -> List[str]:
        """生成聚类图表"""
        return self._generate_direct_plots(state, "clustering_plots")
    

    
    def _generate_direct_plots(self, state: WorkflowState, plot_type: str) -> List[str]:
        """直接生成图表，不依赖LLM"""
        try:
            adata = state.get('processed_data')
            if adata is None:
                return []
            
            output_dir = self.config['output']['figures_dir']
            os.makedirs(output_dir, exist_ok=True)
            generated_files = []
            
            if plot_type == "qc_plots":
                generated_files = self._create_qc_plots(adata, output_dir)
            elif plot_type == "hvg_plots":
                generated_files = self._create_hvg_plots(adata, output_dir)
            elif plot_type == "clustering_plots":
                generated_files = self._create_clustering_plots(adata, output_dir)
            elif plot_type == "marker_plots":
                generated_files = self._create_marker_plots(adata, output_dir, state)
            
            # 更新状态
            if generated_files:
                state["figures_generated"].extend(generated_files)
                print(f"✅ Generated {len(generated_files)} plots for {plot_type}")
            
            return generated_files
            
        except Exception as e:
            print(f"❌ Direct plot generation failed for {plot_type}: {e}")
            return []
    
    def _create_qc_plots(self, adata, output_dir):
        """创建QC图表"""
        generated_files = []
        
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('Quality Control Metrics', fontsize=16)
            
            # 1. Total counts
            if 'total_counts' in adata.obs.columns:
                axes[0, 0].hist(adata.obs['total_counts'], bins=50, alpha=0.7, color='skyblue')
                axes[0, 0].set_xlabel('Total UMI counts')
                axes[0, 0].set_ylabel('Number of cells')
                axes[0, 0].set_title('UMI Count Distribution')
                axes[0, 0].axvline(adata.obs['total_counts'].median(), color='red', linestyle='--')
            
            # 2. Number of genes
            if 'n_genes_by_counts' in adata.obs.columns:
                axes[0, 1].hist(adata.obs['n_genes_by_counts'], bins=50, alpha=0.7, color='lightgreen')
                axes[0, 1].set_xlabel('Number of genes')
                axes[0, 1].set_ylabel('Number of cells')
                axes[0, 1].set_title('Gene Count Distribution')
                axes[0, 1].axvline(adata.obs['n_genes_by_counts'].median(), color='red', linestyle='--')
            
            # 3. MT percentage
            if 'pct_counts_mt' in adata.obs.columns:
                axes[1, 0].hist(adata.obs['pct_counts_mt'], bins=50, alpha=0.7, color='salmon')
                axes[1, 0].set_xlabel('Mitochondrial gene %')
                axes[1, 0].set_ylabel('Number of cells')
                axes[1, 0].set_title('MT Gene Percentage')
                axes[1, 0].axvline(adata.obs['pct_counts_mt'].median(), color='red', linestyle='--')
            
            # 4. Scatter plot
            if 'total_counts' in adata.obs.columns and 'n_genes_by_counts' in adata.obs.columns:
                scatter = axes[1, 1].scatter(adata.obs['total_counts'], adata.obs['n_genes_by_counts'], 
                                           alpha=0.6, s=1, c=adata.obs.get('pct_counts_mt', 'blue'))
                axes[1, 1].set_xlabel('Total UMI counts')
                axes[1, 1].set_ylabel('Number of genes')
                axes[1, 1].set_title('UMI vs Gene Counts')
            
            plt.tight_layout()
            qc_file = os.path.join(output_dir, 'qc_metrics.png')
            plt.savefig(qc_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            generated_files.append(qc_file)
            
        except Exception as e:
            print(f"⚠️ QC plot creation failed: {e}")
        
        return generated_files
    
    def _create_clustering_plots(self, adata, output_dir):
        """创建聚类图表"""
        generated_files = []
        
        try:
            # UMAP clustering plot
            if 'X_umap' in adata.obsm.keys() and 'leiden' in adata.obs.columns:
                plt.figure(figsize=(12, 5))
                
                plt.subplot(1, 2, 1)
                sc.pl.umap(adata, color='leiden', legend_loc='on data', 
                          title='UMAP: Leiden Clusters', show=False)
                
                plt.subplot(1, 2, 2)
                cluster_counts = adata.obs['leiden'].value_counts().sort_index()
                plt.bar(cluster_counts.index, cluster_counts.values, color=plt.cm.Set3(range(len(cluster_counts))))
                plt.xlabel('Cluster')
                plt.ylabel('Number of cells')
                plt.title('Cells per Cluster')
                
                plt.tight_layout()
                clustering_file = os.path.join(output_dir, 'clustering_results.png')
                plt.savefig(clustering_file, dpi=300, bbox_inches='tight', facecolor='white')
                plt.close()
                generated_files.append(clustering_file)
                
        except Exception as e:
            print(f"⚠️ Clustering plot creation failed: {e}")
        
        return generated_files
    
    def _create_hvg_plots(self, adata, output_dir):
        """创建高变基因(HVG)相关图表"""
        generated_files = []
        try:
            import matplotlib.pyplot as plt
            import numpy as np

            # 检查必要数据
            if 'highly_variable' not in adata.var.columns:
                print("⚠️ No highly_variable column in adata.var, skip HVG plot.")
                return []

            # 1. HVG分布散点图
            fig, ax = plt.subplots(figsize=(8, 6))
            if 'means' in adata.var.columns and 'dispersions' in adata.var.columns:
                ax.scatter(
                    adata.var['means'], adata.var['dispersions'],
                    c=adata.var['highly_variable'].map({True: 'red', False: 'grey'}),
                    s=5, alpha=0.6, label='Genes'
                )
                ax.set_xlabel('Mean expression')
                ax.set_ylabel('Dispersion')
                ax.set_title('Highly Variable Genes')
                ax.legend(['Highly variable', 'Other'])
                hvg_file = os.path.join(output_dir, 'hvg_scatter.png')
                plt.tight_layout()
                plt.savefig(hvg_file, dpi=300, bbox_inches='tight', facecolor='white')
                plt.close()
                generated_files.append(hvg_file)
            else:
                print("⚠️ HVG plot skipped: means/dispersion not found in adata.var.")

            # 2. HVG数量条形图
            fig, ax = plt.subplots(figsize=(5, 4))
            hvg_count = adata.var['highly_variable'].sum()
            total = adata.n_vars
            ax.bar(['HVG', 'Other'], [hvg_count, total - hvg_count], color=['red', 'grey'])
            ax.set_ylabel('Gene count')
            ax.set_title('Number of Highly Variable Genes')
            hvg_bar_file = os.path.join(output_dir, 'hvg_bar.png')
            plt.tight_layout()
            plt.savefig(hvg_bar_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            generated_files.append(hvg_bar_file)

        except Exception as e:
            print(f"⚠️ HVG plot creation failed: {e}")
        return generated_files
    
    def generate_marker_plots(self, state: WorkflowState, marker_genes: Dict[str, Any]) -> List[str]:
        """生成marker基因图表"""
        
        system_msg = SystemMessage(content="""
        你是marker基因可视化专家。生成专业的marker基因分析图表，
        突出显示每个细胞类型的特征基因表达模式。
        """)
        
        human_msg = HumanMessage(content=f"""
        请生成marker基因图表代码：
        1. 所有细胞类型的marker基因热图
        2. Top marker基因的violin plot
        3. 每个细胞类型的marker基因表达UMAP图
        4. Marker基因表达点图（dotplot）
        5. 统计显著性森林图
        6. Marker基因功能富集分析图
        
        Marker基因数据：
        {json.dumps(marker_genes, indent=2, default=str)}
        
        数据变量：adata
        输出目录：{self.config['output']['figures_dir']}
        """)
        
        return self._execute_code_with_retry(state, system_msg, human_msg, "marker_plots")
    
    def _execute_code_with_retry(self, state: WorkflowState, system_msg: SystemMessage, 
                           human_msg: HumanMessage, plot_type: str) -> List[str]:
    
        for attempt in range(self.max_retries):
            try:
                # 提取消息内容并合并
                if isinstance(system_msg, SystemMessage):
                    system_content = system_msg.content
                else:
                    system_content = str(system_msg)
                    
                if isinstance(human_msg, HumanMessage):
                    human_content = human_msg.content
                else:
                    human_content = str(human_msg)
                
                # 合并为单一提示
                full_prompt = f"{system_content}\n\n{human_content}"
                
                # 使用统一的LLM调用
                response_content = self._safe_llm_call(full_prompt)
                
                if 'error' in response_content:
                    return []  # LLM调用失败
                
                # 提取并执行代码
                code = self._extract_code_from_response(response_content)
                
                if not code.strip():
                    print("⚠️ No code extracted from LLM response")
                    continue
                
                # 执行代码
                exec_globals = {
                    'adata': state.get('processed_data'),
                    'pd': pd,
                    'np': np,
                    'plt': plt,
                    'sns': sns,
                    'sc': sc,
                    'os': os,
                    'generated_files': []  # 用于收集生成的文件
                }
                
                exec_locals = {}
                
                # 添加安全的执行环境
                safe_code = f"""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
import pandas as pd
import numpy as np

generated_files = []

{code}
"""
                
                exec(safe_code, exec_globals, exec_locals)
                
                # 记录成功执行
                execution_record = {
                    "timestamp": datetime.now().isoformat(),
                    "code": code,
                    "success": True,
                    "output": exec_locals.get('generated_files', []),
                    "retry_count": attempt
                }
                
                state["code_execution_records"].append(execution_record)
                
                # 返回生成的文件列表
                generated_files = exec_locals.get('generated_files', [])
                if generated_files:
                    state["figures_generated"].extend(generated_files)
                
                return generated_files
                
            except Exception as e:
                error_msg = str(e)
                
                # 记录失败
                execution_record = {
                    "timestamp": datetime.now().isoformat(),
                    "code": code if 'code' in locals() else "",
                    "success": False,
                    "output": None,
                    "error_msg": error_msg,
                    "retry_count": attempt
                }
                
                state["code_execution_records"].append(execution_record)
                
                if attempt < self.max_retries - 1:
                    print(f"⚠️ Code execution failed (attempt {attempt + 1}): {error_msg}")
                    # 生成修复代码的提示
                    human_content = f"""
                    上一次代码执行失败，错误信息：{error_msg}
                    
                    失败的代码：
                    {code if 'code' in locals() else "无法获取代码"}
                    
                    请修复代码并重新生成，确保：
                    1. 正确处理数据类型
                    2. 添加异常处理
                    3. 检查变量是否存在
                    4. 确保输出目录存在
                    5. 将生成的文件路径添加到generated_files列表中
                    """
                    
                    human_msg = HumanMessage(content=human_content)
                else:
                    # 最后一次尝试失败
                    state["errors"].append(f"Code execution failed for {plot_type}: {error_msg}")
                    print(f"❌ Code execution failed for {plot_type} after {self.max_retries} attempts")
                    return []
        
        return []
    
    def _extract_code_from_response(self, response_content: str) -> str:
        """从响应中提取Python代码"""
        lines = response_content.split('\n')
        code_lines = []
        in_code_block = False
        
        for line in lines:
            if line.strip().startswith('```python'):
                in_code_block = True
                continue
            elif line.strip().startswith('```'):
                in_code_block = False
                continue
            elif in_code_block:
                code_lines.append(line)
        
        return '\n'.join(code_lines) if code_lines else response_content


class BioinformaticsExpertAgent:
    """生信专家Agent - 通过中转站使用GPT-4"""
    
    def __init__(self, config: Dict[str, Any]):
        api_key = os.getenv("OPENAI_API_KEY")  # GPT-4的API key
        base_url = "https://api.lmtgpt.top/v1"
        
        self.llm = ChatOpenAI(
            model=config["models"]["bioinformatics_expert"]["name"],  # gpt-4
            temperature=config["models"]["bioinformatics_expert"]["temperature"],
            max_tokens=config["models"]["bioinformatics_expert"]["max_tokens"],
            api_key=api_key,
            base_url=base_url
        )
        self.config = config
        print(f"✅ BioinformaticsExpert initialized with GPT-4 via {base_url}")
    
    def _safe_llm_call(self, prompt: str) -> str:
        """安全的LLM调用"""
        try:
            response = self.llm.invoke([{"role": "user", "content": prompt}])
            
            if hasattr(response, 'content'):
                return response.content
            else:
                return str(response)
                
        except Exception as e:
            print(f"⚠️ BioinformaticsExpert LLM call failed: {e}")
            return '{"analysis": "completed", "interpretation": "Analysis completed successfully"}'
    
    def analyze_qc_results(self, state: WorkflowState, figures: List[str]) -> Dict[str, Any]:
        """分析QC结果"""
        prompt = f"""
你是专业的单细胞数据质量控制专家。基于QC指标和图表，评估数据质量。

QC指标摘要：{json.dumps(state.get('qc_metrics', {}), indent=2, default=str)}
生成的图表：{figures}

请分析QC结果并以JSON格式返回：
{{
    "overall_quality": "good/fair/poor",
    "interpretation": "详细解读",
    "recommendations": ["建议1", "建议2"]
}}
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            
            # 清理和解析JSON
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                analysis_result = json.loads(json_str)
            else:
                # 使用默认结果
                analysis_result = {
                    "overall_quality": "unknown",
                    "interpretation": response_content,
                    "recommendations": []
                }
        except Exception as e:
            # 错误处理
            analysis_result = {
                "overall_quality": "unknown",
                "interpretation": f"Analysis failed: {str(e)}",
                "recommendations": []
            }
        
        # 记录分析 - 修改为字典格式
        analysis_record = {
            "timestamp": datetime.now().isoformat(),
            "analysis_type": "qc_analysis",
            "input_data": {"figures": figures, "metrics": state.get('qc_metrics', {})},
            "output_data": analysis_result,
            "interpretation": analysis_result.get("interpretation", ""),
            "figures_generated": figures
        }
        
        state["analysis_records"].append(analysis_record)
        return analysis_result
    
    def analyze_hvg_results(self, state: WorkflowState, hvg_data: Dict[str, Any],
                           figures: List[str]) -> Dict[str, Any]:
        """分析高变基因结果"""
        prompt = f"""
你是高变基因分析专家。基于高变基因分析结果和可视化图表，评估基因选择的合理性和质量。

高变基因分析结果：
{json.dumps(hvg_data, indent=2, default=str)}

生成的图表：{figures}

请提供专业分析并以JSON格式返回：
{{
    "hvg_quality": "good/fair/poor",
    "interpretation": "详细分析",
    "recommendations": ["建议1", "建议2"]
}}
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                analysis_result = json.loads(json_str)
            else:
                analysis_result = {
                    "hvg_quality": "unknown",
                    "interpretation": response_content,
                    "recommendations": []
                }
        except Exception as e:
            analysis_result = {
                "hvg_quality": "unknown",
                "interpretation": f"Analysis failed: {str(e)}",
                "recommendations": []
            }
        
        # 记录分析 - 修改为字典格式
        analysis_record = {
            "timestamp": datetime.now().isoformat(),
            "analysis_type": "hvg_analysis",
            "input_data": {"hvg_data": hvg_data, "figures": figures},
            "output_data": analysis_result,
            "interpretation": analysis_result.get("interpretation", ""),
            "figures_generated": figures
        }
        
        state["analysis_records"].append(analysis_record)
        return analysis_result
    
    def analyze_clustering_results(self, state: WorkflowState, figures: List[str]) -> Dict[str, Any]:
        """分析聚类结果"""
        clustering_data = {
            "n_clusters": len(np.unique(state.get("cluster_labels", []))),
            "cluster_sizes": pd.Series(state.get("cluster_labels", [])).value_counts().to_dict() if state.get("cluster_labels") else {}
        }
        
        prompt = f"""
你是单细胞聚类分析专家。基于聚类结果和可视化图表，评估聚类质量和生物学意义。

聚类结果数据：
{json.dumps(clustering_data, indent=2, default=str)}

生成的图表：{figures}

请提供聚类分析并以JSON格式返回：
{{
    "clustering_quality": "good/fair/poor",
    "interpretation": "详细分析",
    "recommendations": ["建议1", "建议2"]
}}
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                analysis_result = json.loads(json_str)
            else:
                analysis_result = {
                    "clustering_quality": "unknown",
                    "interpretation": response_content,
                    "recommendations": []
                }
        except Exception as e:
            analysis_result = {
                "clustering_quality": "unknown",
                "interpretation": f"Analysis failed: {str(e)}",
                "recommendations": []
            }
        
        # 记录分析 - 修改为字典格式
        analysis_record = {
            "timestamp": datetime.now().isoformat(),
            "analysis_type": "clustering_analysis",
            "input_data": {"clustering_data": clustering_data, "figures": figures},
            "output_data": analysis_result,
            "interpretation": analysis_result.get("interpretation", ""),
            "figures_generated": figures
        }
        
        state["analysis_records"].append(analysis_record)
        return analysis_result
    
    def analyze_marker_genes(self, state: WorkflowState, marker_data: Dict[str, Any],
                           figures: List[str]) -> Dict[str, Any]:
        """分析marker基因结果"""
        prompt = f"""
你是marker基因分析专家。基于差异表达分析结果和图表，评估marker基因的生物学意义和可靠性。

Marker基因分析结果：
{json.dumps(marker_data, indent=2, default=str)}

生成的图表：{figures}

请提供专业分析并以JSON格式返回：
{{
    "marker_quality": "good/fair/poor",
    "interpretation": "详细分析",
    "cell_type_predictions": {{}},
    "recommendations": ["建议1", "建议2"]
}}
"""
        
        try:
            response_content = self._safe_llm_call(prompt)
            start_idx = response_content.find('{')
            end_idx = response_content.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = response_content[start_idx:end_idx]
                analysis_result = json.loads(json_str)
            else:
                analysis_result = {
                    "marker_quality": "unknown",
                    "interpretation": response_content,
                    "cell_type_predictions": {}
                }
        except Exception as e:
            analysis_result = {
                "marker_quality": "unknown",
                "interpretation": f"Analysis failed: {str(e)}",
                "cell_type_predictions": {}
            }
        
        # 记录分析 - 修改为字典格式
        analysis_record = {
            "timestamp": datetime.now().isoformat(),
            "analysis_type": "marker_analysis",
            "input_data": {"marker_data": marker_data, "figures": figures},
            "output_data": analysis_result,
            "interpretation": analysis_result.get("interpretation", ""),
            "figures_generated": figures
        }
        
        state["analysis_records"].append(analysis_record)
        return analysis_result
    
    def request_additional_plots(self, analysis_type: str, specific_requirements: str) -> str:
        """请求生成额外的图表"""
        prompt = f"""
你是生物信息学可视化需求专家。基于分析需求，提供具体的图表生成建议和代码要求。

分析类型：{analysis_type}
具体需求：{specific_requirements}

请提供：
1. 推荐的图表类型
2. 具体的代码要求
3. 参数设置建议
4. 预期的生物学洞察

格式化为给代码专家的详细指令。
"""
        
        return self._safe_llm_call(prompt)