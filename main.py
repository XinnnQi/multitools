import os
import sys
from dotenv import load_dotenv
import warnings
import scanpy as sc
import matplotlib
matplotlib.use('Agg')  

# 加载环境变量
load_dotenv()

# 忽略一些警告
warnings.filterwarnings('ignore')

# 设置scanpy日志级别
sc.settings.verbosity = 1

from workflow import MarkerGeneWorkflow
from utils.helpers import setup_plotting_style

def main():
    """主函数"""
    
    print("🧬 Marker Gene Discovery Multi-Agent System")
    print("=" * 60)
    
    # 检查必要的环境变量
    required_env_vars = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"❌ Missing environment variables: {', '.join(missing_vars)}")
        print("Please check your .env file")
        return
    
    # 设置绘图样式
    setup_plotting_style()
    
    # 创建工作流实例
    try:
        workflow = MarkerGeneWorkflow("config.yaml")
        print("✅ Workflow initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize workflow: {str(e)}")
        return
    
    # 执行工作流
    try:
        final_state = workflow.run()
        
        # 输出最终结果
        print("\n🎯 Final Results:")
        print("-" * 40)
        
        if final_state.get("marker_genes"):
            for cluster, markers in final_state["marker_genes"].items():
                print(f"\n{cluster}:")
                for i, marker in enumerate(markers[:5], 1):
                    gene = marker["gene"]
                    pval = marker.get("pval_adj", "N/A")
                    logfc = marker.get("logfoldchange", "N/A")
                    print(f"  {i}. {gene} (p-adj: {pval:.2e}, logFC: {logfc:.2f})")
        
        if final_state.get("figures_generated"):
            print(f"\n📊 Generated {len(final_state['figures_generated'])} figures")
            
        if final_state.get("final_report"):
            print(f"\n📋 Final report available in outputs/reports/")
            
        if final_state.get("errors"):
            print(f"\n⚠️ {len(final_state['errors'])} errors encountered")
            
    except Exception as e:
        print(f"❌ Workflow execution failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()