import os
import json
import requests
import pandas as pd
import numpy as np
import scanpy as sc
import anndata
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import serpapi


class DataProcessingTool:
    """数据处理工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def load_data(self, file_path: str) -> anndata.AnnData:
        """加载数据"""
        try:
            if not os.path.exists(file_path):
                print(f"Data file not found: {file_path}")
                print("Downloading PBMC3k dataset...")
                
                # 创建目录
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                
                # 下载数据
                adata = sc.datasets.pbmc3k_processed()
                
                # 保存数据
                adata.write(file_path)
                print(f"Dataset downloaded and saved to {file_path}")
            else:
                # 根据文件扩展名加载数据
                if file_path.endswith('.h5ad'):
                    adata = sc.read_h5ad(file_path)
                elif file_path.endswith('.h5'):
                    adata = sc.read_10x_h5(file_path)
                elif file_path.endswith('.csv'):
                    adata = sc.read_csv(file_path).T  
                else:
                    raise ValueError(f"Unsupported file format: {file_path}")
            
            # 确保基因名唯一 
            if hasattr(adata.var_names, 'duplicated'):
                # 检查是否有重复的基因名
                if adata.var_names.duplicated().any():
                    print("Found duplicated gene names, making unique...")
                    adata.var_names_unique()
                else:
                    pass
            
            # 确保观测名唯一
            if hasattr(adata.obs_names, 'duplicated'):
                if adata.obs_names.duplicated().any():
                    print("Found duplicated cell names, making unique...")
                    adata.obs_names_unique()
            
            # 基本验证
            if adata.X is None:
                raise ValueError("Data matrix X is None")
            
            if adata.n_obs == 0 or adata.n_vars == 0:
                raise ValueError(f"Invalid data dimensions: {adata.n_obs} cells, {adata.n_vars} genes")
            
            print(f"Data loaded successfully: {adata.n_obs} cells, {adata.n_vars} genes")
            return adata
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            #模拟数据备选
            return self._create_dummy_data()
    
    def _create_dummy_data(self) -> anndata.AnnData:
        """创建示例数据作为备用"""
        print("Creating dummy PBMC data for testing...")
        
        # 创建模拟的单细胞数据
        n_cells = 1000
        n_genes = 2000
        
        # 生成随机表达矩阵
        np.random.seed(42)
        X = np.random.negative_binomial(5, 0.3, size=(n_cells, n_genes)).astype(np.float32)
        
        # 创建基因名（包括一些已知的marker基因）
        known_genes = ['CD4', 'CD8A', 'CD8B', 'MS4A1', 'CD79A', 'CD79B', 
                      'GNLY', 'NKG7', 'LYZ', 'S100A9', 'FCER1A', 'CST3']
        random_genes = [f'GENE_{i:04d}' for i in range(n_genes - len(known_genes))]
        gene_names = known_genes + random_genes
        
        # 创建细胞名
        cell_names = [f'CELL_{i:04d}' for i in range(n_cells)]
        
        # 创建AnnData对象
        adata = anndata.AnnData(
            X=X,
            obs=pd.DataFrame(index=cell_names),
            var=pd.DataFrame(index=gene_names)
        )
        
        return adata
    
    def calculate_qc_metrics(self, adata: anndata.AnnData) -> Dict[str, Any]:
        """计算QC指标"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        # 确保数据是可修改的
        adata = adata.copy()
        
        # 标识线粒体基因 - 更灵活的匹配
        mt_gene_patterns = ['MT-', 'mt-', 'Mt-']
        adata.var['mt'] = False
        for pattern in mt_gene_patterns:
            adata.var['mt'] = adata.var['mt'] | adata.var_names.str.startswith(pattern)
        
        # 标识核糖体基因
        ribo_patterns = ['RPS', 'RPL', 'rps', 'rpl']
        adata.var['ribo'] = False
        for pattern in ribo_patterns:
            adata.var['ribo'] = adata.var['ribo'] | adata.var_names.str.startswith(pattern)
        
        # 计算QC指标
        sc.pp.calculate_qc_metrics(
            adata, 
            percent_top=None, 
            log1p=False, 
            inplace=True
        )
        
        # 计算线粒体和核糖体基因比例
        if 'total_counts_mt' in adata.obs.columns:
            adata.obs['pct_counts_mt'] = (
                adata.obs['total_counts_mt'] / adata.obs['total_counts'] * 100
            )
        else:
            adata.obs['pct_counts_mt'] = 0.0
            
        if 'total_counts_ribo' in adata.obs.columns:
            adata.obs['pct_counts_ribo'] = (
                adata.obs['total_counts_ribo'] / adata.obs['total_counts'] * 100
            )
        else:
            adata.obs['pct_counts_ribo'] = 0.0
        
        # 生成QC摘要
        def safe_stat(series, func, default=0.0):
            try:
                if len(series) == 0 or series.isnull().all():
                    return default
                return float(func(series.dropna()))
            except Exception:
                return default

        qc_summary = {
            'n_cells': int(adata.n_obs),
            'n_genes': int(adata.n_vars),
            'total_counts_stats': {
                'mean': safe_stat(adata.obs['total_counts'], np.mean),
                'median': safe_stat(adata.obs['total_counts'], np.median),
                'std': safe_stat(adata.obs['total_counts'], np.std)
            },
            'n_genes_stats': {
                'mean': safe_stat(adata.obs['n_genes_by_counts'], np.mean),
                'median': safe_stat(adata.obs['n_genes_by_counts'], np.median),
                'std': safe_stat(adata.obs['n_genes_by_counts'], np.std)
            },
            'mt_stats': {
                'mean': safe_stat(adata.obs['pct_counts_mt'], np.mean),
                'median': safe_stat(adata.obs['pct_counts_mt'], np.median),
                'std': safe_stat(adata.obs['pct_counts_mt'], np.std)
            },
            'ribo_stats': {
                'mean': safe_stat(adata.obs['pct_counts_ribo'], np.mean),
                'median': safe_stat(adata.obs['pct_counts_ribo'], np.median),
                'std': safe_stat(adata.obs['pct_counts_ribo'], np.std)
            }
        }
        
        return qc_summary
    
    def filter_data(self, adata: anndata.AnnData, thresholds: Dict[str, float]) -> anndata.AnnData:
        """根据阈值过滤数据"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        adata_filtered = adata.copy()
        
        print(f"Before filtering: {adata_filtered.n_obs} cells, {adata_filtered.n_vars} genes")
        
        # 过滤基因（在足够多的细胞中表达）
        min_cells = thresholds.get('min_cells', 3)
        sc.pp.filter_genes(adata_filtered, min_cells=min_cells)
        print(f"After gene filtering: {adata_filtered.n_vars} genes")
        
        # 过滤细胞
        # 最小基因数
        min_genes = thresholds.get('min_genes', 200)
        sc.pp.filter_cells(adata_filtered, min_genes=min_genes)
        print(f"After min genes filtering: {adata_filtered.n_obs} cells")
        
        # 最大基因数（去除可能的双细胞）
        max_genes = thresholds.get('max_genes', 5000)
        if 'n_genes_by_counts' in adata_filtered.obs.columns:
            adata_filtered = adata_filtered[
                adata_filtered.obs.n_genes_by_counts < max_genes, :
            ]
            print(f"After max genes filtering: {adata_filtered.n_obs} cells")
        
        # 线粒体基因比例
        mt_threshold = thresholds.get('mt_threshold', 20)
        if 'pct_counts_mt' in adata_filtered.obs.columns:
            adata_filtered = adata_filtered[
                adata_filtered.obs.pct_counts_mt < mt_threshold, :
            ]
            print(f"After MT filtering: {adata_filtered.n_obs} cells")
        
        # 核糖体基因比例
        if 'ribo_threshold' in thresholds and 'pct_counts_ribo' in adata_filtered.obs.columns:
            adata_filtered = adata_filtered[
                adata_filtered.obs.pct_counts_ribo < thresholds['ribo_threshold'], :
            ]
            print(f"After ribosomal filtering: {adata_filtered.n_obs} cells")
        
        print(f"Final filtered data: {adata_filtered.n_obs} cells, {adata_filtered.n_vars} genes")
        
        return adata_filtered
    
    def normalize_data(self, adata: anndata.AnnData) -> anndata.AnnData:
        """标准化数据"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        adata_norm = adata.copy()
        
        # 保存原始数据
        adata_norm.raw = adata_norm
        
        # 标准化到每个细胞10,000个转录本
        target_sum = self.config.get('data_processing', {}).get('normalization', {}).get('target_sum', 10000)
        sc.pp.normalize_total(adata_norm, target_sum=target_sum)
        
        # 对数转换
        log_transform = self.config.get('data_processing', {}).get('normalization', {}).get('log_transform', True)
        if log_transform:
            sc.pp.log1p(adata_norm)
        
        print("Data normalization completed")
        return adata_norm

class HVGAnalysisTool:
    """高变基因分析工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def identify_hvg(self, adata: anndata.AnnData) -> Tuple[anndata.AnnData, Dict[str, Any]]:
        """识别高变基因"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        adata_hvg = adata.copy()
        
        # 确保数据格式正确
        if hasattr(adata_hvg, 'raw') and adata_hvg.raw is not None:
            # 如果存在raw数据，使用raw数据进行HVG分析
            adata_hvg = adata_hvg.raw.to_adata()
        
        print(f"HVG analysis on {adata_hvg.n_obs} cells, {adata_hvg.n_vars} genes")
        
        # 计算高变基因
        try:
            sc.pp.highly_variable_genes(
                adata_hvg,
                min_mean=self.config['data_processing']['highly_variable_genes']['min_mean'],
                max_mean=self.config['data_processing']['highly_variable_genes']['max_mean'],
                min_disp=self.config['data_processing']['highly_variable_genes']['min_disp'],
                n_top_genes=self.config['data_processing']['highly_variable_genes']['n_top_genes']
            )
        except Exception as e:
            print(f"⚠️ HVG calculation with parameters failed: {e}")
            # 使用默认参数重试
            sc.pp.highly_variable_genes(adata_hvg, n_top_genes=2000)
        
        # 检查是否成功添加了highly_variable列
        if 'highly_variable' not in adata_hvg.var.columns:
            print("⚠️ HVG calculation failed, marking all genes as highly variable")
            adata_hvg.var['highly_variable'] = True
            adata_hvg.var['highly_variable'][:2000] = True
            adata_hvg.var['highly_variable'][2000:] = False
        
        # 统计信息
        n_hvg = int(adata_hvg.var.highly_variable.sum())
        hvg_stats = {
            'n_highly_variable': n_hvg,
            'total_genes': int(len(adata_hvg.var)),
            'hvg_percentage': float(n_hvg / len(adata_hvg.var) * 100),
            'top_hvg_genes': adata_hvg.var[adata_hvg.var.highly_variable].index[:20].tolist()
        }
        
        # 如果有dispersions_norm列，添加统计
        if 'dispersions_norm' in adata_hvg.var.columns:
            hvg_stats['mean_dispersion'] = float(
                adata_hvg.var[adata_hvg.var.highly_variable]['dispersions_norm'].mean()
            )
        else:
            hvg_stats['mean_dispersion'] = 1.0
        
        print(f"Identified {n_hvg} highly variable genes ({hvg_stats['hvg_percentage']:.1f}%)")
        
        return adata_hvg, hvg_stats


class ClusteringTool:
    """聚类分析工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def perform_clustering(self, adata: anndata.AnnData) -> anndata.AnnData:
        """执行完整的聚类流程"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        adata_clust = adata.copy()
        
        # 检查是否有highly_variable列
        if 'highly_variable' not in adata_clust.var.columns:
            print("⚠️ No highly_variable column found, using all genes")
            adata_clust.var['highly_variable'] = True
        
        print(f"Clustering with {adata_clust.var.highly_variable.sum()} highly variable genes")
        
        # 只保留高变基因进行下游分析
        adata_clust = adata_clust[:, adata_clust.var.highly_variable]
        
        print(f"After HVG filtering: {adata_clust.n_obs} cells, {adata_clust.n_vars} genes")
        
        # 标准化
        sc.pp.scale(adata_clust, max_value=10)
        
        # 主成分分析
        n_pcs = min(self.config['data_processing']['clustering']['n_pcs'], adata_clust.n_vars - 1)
        sc.tl.pca(adata_clust, svd_solver='arpack', n_comps=n_pcs)
        
        # 计算邻接图
        sc.pp.neighbors(
            adata_clust,
            n_neighbors=self.config['data_processing']['clustering']['n_neighbors'],
            n_pcs=n_pcs
        )
        
        # Leiden聚类
        sc.tl.leiden(
            adata_clust,
            resolution=self.config['data_processing']['clustering']['resolution']
        )
        
        # UMAP降维
        sc.tl.umap(adata_clust)
        
        # t-SNE降维
        try:
            sc.tl.tsne(adata_clust, n_pcs=n_pcs)
        except Exception as e:
            print(f"⚠️ t-SNE failed: {e}")
        
        n_clusters = len(adata_clust.obs['leiden'].unique())
        print(f"Clustering complete: {n_clusters} clusters identified")
        
        return adata_clust

class MarkerGeneTool:
    """Marker基因发现工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def find_marker_genes(self, adata: anndata.AnnData) -> Dict[str, Any]:
        """发现marker基因"""
        
        if adata is None:
            raise ValueError("Input data is None")
        
        # 检查是否有聚类结果
        if 'leiden' not in adata.obs.columns:
            raise ValueError("No clustering results found. Please run clustering first.")
        
        print(f"Finding markers for {len(adata.obs['leiden'].unique())} clusters")
        
        # 差异表达分析
        try:
            sc.tl.rank_genes_groups(
                adata,
                'leiden',
                method=self.config['data_processing']['marker_discovery']['method'],
                min_logfoldchange=self.config['data_processing']['marker_discovery']['min_logfoldchange'],
                min_in_group_fraction=self.config['data_processing']['marker_discovery']['min_pct']
            )
        except Exception as e:
            print(f"⚠️ Marker gene analysis failed: {e}")
            # 使用默认参数重试
            sc.tl.rank_genes_groups(adata, 'leiden', method='wilcoxon')
        
        # 提取结果
        marker_results = {}
        result = adata.uns['rank_genes_groups']
        groups = result['names'].dtype.names
        
        for group in groups:
            genes = result['names'][group]
            pvals = result['pvals_adj'][group]
            # 修正logfcs为tuple或array的情况，确保为一维list
            logfcs_raw = result.get('logfoldchanges', None)
            if logfcs_raw is not None:
                logfcs = logfcs_raw[group]
                # 如果是tuple或array，转为一维list
                logfcs = [float(x[0]) if isinstance(x, (tuple, list, np.ndarray)) else float(x) for x in logfcs]
            else:
                logfcs = [0.0] * len(genes)
            scores = result['scores'][group]
            # 过滤显著的marker基因
            significant_markers = []
            max_pvalue = self.config['data_processing']['marker_discovery']['max_pvalue']
            for i, (gene, pval, logfc, score) in enumerate(zip(genes, pvals, logfcs, scores)):
                # logfc 已保证为 float
                if pval < max_pvalue:
                    significant_markers.append({
                        'gene': str(gene),
                        'pval_adj': float(pval),
                        'logfoldchange': logfc,
                        'score': float(score),
                        'rank': i + 1
                    })
            marker_results[f'cluster_{group}'] = significant_markers
        
        # 统计信息
        marker_stats = {
            'n_clusters': len(groups),
            'total_markers': sum(len(markers) for markers in marker_results.values()),
            'avg_markers_per_cluster': np.mean([len(markers) for markers in marker_results.values()]),
            'top_markers_summary': {
                cluster: [m['gene'] for m in markers[:5]] 
                for cluster, markers in marker_results.items()
            }
        }
        
        print(f"Found {marker_stats['total_markers']} total marker genes")
        
        return {
            'marker_genes': marker_results,
            'statistics': marker_stats
        }


class LiteratureSearchTool:
    """文献搜索工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        # 修正环境变量名
        self.serpapi_key = os.getenv("SERPER_API_KEY")
        self.use_serpapi = self.serpapi_key is not None
        
        if not self.use_serpapi:
            print("⚠️ SerpAPI not available, using alternative literature search")
    
    def search_gene_literature(self, gene_name: str, cell_type: str = None) -> Dict[str, Any]:
        """搜索基因相关文献"""
        
        if self.use_serpapi:
            return self._search_with_serpapi(gene_name, cell_type)
        else:
            return self._search_with_pubmed_api(gene_name, cell_type)
    
    def _search_with_serpapi(self, gene_name: str, cell_type: str = None) -> Dict[str, Any]:
        """使用SerpAPI搜索"""
        
        # 构建搜索查询
        query_terms = [gene_name, "marker gene", "single cell"]
        if cell_type:
            query_terms.append(cell_type)
        
        query_terms.extend(self.config['literature_search']['search_terms'])
        search_query = " ".join(query_terms)
        
        try:
            params = {
                "q": search_query,
                "engine": "google_scholar",
                "api_key": self.serpapi_key,
                "num": self.config['literature_search']['max_results']
            }
            results = serpapi.search(params)
            
            if "organic_results" in results:
                literature_evidence = []
                for result in results["organic_results"]:
                    literature_evidence.append({
                        "title": result.get("title", ""),
                        "authors": result.get("publication_info", {}).get("authors", []),
                        "year": self._extract_year(result.get("publication_info", {}).get("summary", "")),
                        "citation_count": result.get("inline_links", {}).get("cited_by", {}).get("total", 0),
                        "url": result.get("link", ""),
                        "snippet": result.get("snippet", "")
                    })
                
                return {
                    "gene": gene_name,
                    "cell_type": cell_type,
                    "search_query": search_query,
                    "total_results": len(literature_evidence),
                    "literature_evidence": literature_evidence,
                    "search_timestamp": datetime.now().isoformat(),
                    "search_method": "serpapi"
                }
            else:
                return {
                    "gene": gene_name,
                    "error": "No results found",
                    "search_query": search_query,
                    "search_method": "serpapi"
                }
                
        except Exception as e:
            print(f"SerpAPI search failed: {e}")
            return self._search_with_pubmed_api(gene_name, cell_type)
    
    def _search_with_pubmed_api(self, gene_name: str, cell_type: str = None) -> Dict[str, Any]:
        """使用PubMed API作为备选方案"""
        
        # 构建搜索查询
        query_terms = [gene_name, "marker gene", "single cell"]
        if cell_type:
            query_terms.append(cell_type.replace(" ", "+"))
        
        search_query = "+".join(query_terms)
        
        try:
            # PubMed Search API
            search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            search_params = {
                "db": "pubmed",
                "term": search_query,
                "retmax": self.config['literature_search']['max_results'],
                "retmode": "json"
            }
            # 增加 PubMed API Key 支持
            pubmed_api_key = os.getenv("PubMed_API_KEY")
            if pubmed_api_key:
                search_params["api_key"] = pubmed_api_key
            
            search_response = requests.get(search_url, params=search_params, timeout=10)
            search_data = search_response.json()
            
            if "esearchresult" in search_data and "idlist" in search_data["esearchresult"]:
                pmids = search_data["esearchresult"]["idlist"]
                
                if pmids:
                    # 获取文章详细信息
                    literature_evidence = self._fetch_pubmed_details(pmids)
                    
                    return {
                        "gene": gene_name,
                        "cell_type": cell_type,
                        "search_query": search_query,
                        "total_results": len(literature_evidence),
                        "literature_evidence": literature_evidence,
                        "search_timestamp": datetime.now().isoformat(),
                        "search_method": "pubmed_api"
                    }
            
            return {
                "gene": gene_name,
                "error": "No results found in PubMed",
                "search_query": search_query,
                "search_method": "pubmed_api"
            }
            
        except Exception as e:
            return {
                "gene": gene_name,
                "error": f"PubMed search failed: {str(e)}",
                "search_query": search_query,
                "search_method": "pubmed_api"
            }
    
    def _fetch_pubmed_details(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """获取PubMed文章详细信息"""
        
        literature_evidence = []
        
        try:
            # PubMed eFetch API
            fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml"
            }
            
            fetch_response = requests.get(fetch_url, params=fetch_params, timeout=15)
            
            if fetch_response.status_code == 200:
                # 简单的XML解析（这里可以使用更复杂的解析器）
                xml_content = fetch_response.text
                
                # 基本的文章信息提取
                for pmid in pmids[:5]:  # 限制数量
                    literature_evidence.append({
                        "title": f"PubMed Article {pmid}",
                        "authors": ["Unknown"],
                        "year": "Unknown",
                        "citation_count": 0,
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        "snippet": "Available on PubMed",
                        "pmid": pmid
                    })
            
        except Exception as e:
            print(f"Failed to fetch PubMed details: {e}")
        
        return literature_evidence
    
    def _extract_year(self, summary_text: str) -> str:
        """从摘要文本中提取年份"""
        import re
        year_match = re.search(r'\b(19|20)\d{2}\b', summary_text)
        return year_match.group() if year_match else "Unknown"
    
    def batch_search_markers(self, marker_genes: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """批量搜索marker基因文献"""
        
        literature_results = {}
        
        for cluster, genes in marker_genes.items():
            cluster_literature = {}
            
            # 只搜索前3个marker基因
            top_genes = genes[:3]
            
            print(f"   Searching literature for {cluster} ({len(top_genes)} genes)")
            
            for gene_info in top_genes:
                gene_name = gene_info['gene']
                
                # 搜索文献
                literature = self.search_gene_literature(gene_name)
                cluster_literature[gene_name] = literature
                
                # 添加延时避免API限制
                import time
                time.sleep(1)
            
            literature_results[cluster] = cluster_literature
        
        return literature_results

# # 如果无法使用文献搜索，提供模拟数据，测试用
# class MockLiteratureSearchTool:
#     """模拟文献搜索工具"""
    
#     def __init__(self, config: Dict[str, Any]):
#         self.config = config
        
#     
#         self.known_markers = {
#             'CD4': {'support': True, 'confidence': 0.9, 'papers': 50},
#             'CD8A': {'support': True, 'confidence': 0.9, 'papers': 45},
#             'CD8B': {'support': True, 'confidence': 0.9, 'papers': 40},
#             'MS4A1': {'support': True, 'confidence': 0.8, 'papers': 35},
#             'CD79A': {'support': True, 'confidence': 0.8, 'papers': 30},
#             'CD79B': {'support': True, 'confidence': 0.8, 'papers': 25},
#             'GNLY': {'support': True, 'confidence': 0.7, 'papers': 20},
#             'NKG7': {'support': True, 'confidence': 0.7, 'papers': 18},
#             'LYZ': {'support': True, 'confidence': 0.6, 'papers': 15},
#             'S100A9': {'support': True, 'confidence': 0.6, 'papers': 12}
#         }
    
#     def search_gene_literature(self, gene_name: str, cell_type: str = None) -> Dict[str, Any]:
#         """模拟文献搜索"""
        
#         if gene_name in self.known_markers:
#             marker_info = self.known_markers[gene_name]
            
#             literature_evidence = []
#             for i in range(min(3, marker_info['papers'] // 10)):
#                 literature_evidence.append({
#                     "title": f"{gene_name} as a marker gene in {cell_type or 'immune cells'}",
#                     "authors": ["Smith, J.", "Johnson, A.", "Brown, M."],
#                     "year": str(2020 + i),
#                     "citation_count": marker_info['papers'] - i * 5,
#                     "url": f"https://mock-journal.com/{gene_name.lower()}-{i}",
#                     "snippet": f"Study of {gene_name} expression in single-cell analysis..."
#                 })
            
#             return {
#                 "gene": gene_name,
#                 "cell_type": cell_type,
#                 "search_query": f"{gene_name} marker gene",
#                 "total_results": len(literature_evidence),
#                 "literature_evidence": literature_evidence,
#                 "search_timestamp": datetime.now().isoformat(),
#                 "search_method": "mock"
#             }
#         else:
#             return {
#                 "gene": gene_name,
#                 "cell_type": cell_type,
#                 "search_query": f"{gene_name} marker gene",
#                 "total_results": 0,
#                 "literature_evidence": [],
#                 "search_timestamp": datetime.now().isoformat(),
#                 "search_method": "mock",
#                 "note": "Novel marker - limited literature support"
#             }
    
    # def batch_search_markers(self, marker_genes: Dict[str, List[Dict]]) -> Dict[str, Any]:
    #     """批量模拟搜索"""
        
    #     literature_results = {}
        
    #     for cluster, genes in marker_genes.items():
    #         cluster_literature = {}
            
    #         for gene_info in genes[:3]:
    #             gene_name = gene_info['gene']
    #             literature = self.search_gene_literature(gene_name)
    #             cluster_literature[gene_name] = literature
            
    #         literature_results[cluster] = cluster_literature
        
    #     return literature_results

class ValidationTool:
    """验证工具"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def validate_markers_with_literature(self, marker_genes: Dict[str, List[Dict]], 
                                       literature_evidence: Dict[str, Any]) -> Dict[str, Any]:
        """基于文献证据验证marker基因"""
        
        validation_results = {}
        
        for cluster, genes in marker_genes.items():
            cluster_validation = {
                "validated_genes": [],
                "literature_supported": [],
                "novel_markers": [],
                "validation_summary": {}
            }
            
            cluster_literature = literature_evidence.get(cluster, {})
            
            for gene_info in genes[:10]:  # 验证前10个基因
                gene_name = gene_info['gene']
                gene_literature = cluster_literature.get(gene_name, {})
                
                # 检查文献支持
                literature_support = self._assess_literature_support(gene_literature)
                
                validation_entry = {
                    "gene": gene_name,
                    "statistical_significance": gene_info.get('pval_adj', 1.0) < 0.05,
                    "effect_size": abs(gene_info.get('logfoldchange', 0)) > 0.25,
                    "literature_support": literature_support,
                    "validation_score": self._calculate_validation_score(gene_info, literature_support)
                }
                
                cluster_validation["validated_genes"].append(validation_entry)
                
                if literature_support["has_support"]:
                    cluster_validation["literature_supported"].append(gene_name)
                else:
                    cluster_validation["novel_markers"].append(gene_name)
            
            
            cluster_validation["validation_summary"] = {
                "total_genes_validated": len(cluster_validation["validated_genes"]),
                "literature_supported_count": len(cluster_validation["literature_supported"]),
                "novel_markers_count": len(cluster_validation["novel_markers"]),
                "average_validation_score": np.mean([
                    g["validation_score"] for g in cluster_validation["validated_genes"]
                ])
            }
            
            validation_results[cluster] = cluster_validation
        
        return validation_results
    
    def _assess_literature_support(self, gene_literature: Dict[str, Any]) -> Dict[str, Any]:
        """评估基因的文献支持"""
        
        if "error" in gene_literature:
            return {"has_support": False, "confidence": 0.0, "evidence_count": 0}
        
        literature_evidence = gene_literature.get("literature_evidence", [])
        
        if not literature_evidence:
            return {"has_support": False, "confidence": 0.0, "evidence_count": 0}
        
        # 评估文献质量
        high_quality_papers = 0
        total_citations = 0
        
        for paper in literature_evidence:
            citation_count = paper.get("citation_count", 0)
            total_citations += citation_count
            
            if citation_count > 10:  # 被引用超过10次认为是高质量论文
                high_quality_papers += 1
        
        confidence = min(1.0, (high_quality_papers * 0.3 + len(literature_evidence) * 0.1))
        
        return {
            "has_support": len(literature_evidence) > 0,
            "confidence": confidence,
            "evidence_count": len(literature_evidence),
            "high_quality_papers": high_quality_papers,
            "total_citations": total_citations
        }
    
    def _calculate_validation_score(self, gene_info: Dict[str, Any], 
                                  literature_support: Dict[str, Any]) -> float:
        """计算基因验证得分"""
        
        # 统计显著性得分
        stat_score = 1.0 if gene_info.get('pval_adj', 1.0) < 0.05 else 0.0
        
        # 效应量得分
        effect_score = min(1.0, abs(gene_info.get('logfoldchange', 0)) / 2.0)
        
        # 文献支持得分
        literature_score = literature_support.get("confidence", 0.0)
        
        # 综合得分
        validation_score = (stat_score * 0.3 + effect_score * 0.3 + literature_score * 0.4)
        
        return validation_score