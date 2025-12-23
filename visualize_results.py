"""
Script để vẽ đồ thị so sánh kết quả các models từ file .npz
Chạy: python visualize_results.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Thiết lập style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Tạo thư mục Plots nếu chưa có
os.makedirs("Plots", exist_ok=True)


def load_results_from_npz():
    """Load kết quả từ các file .npz"""
    results = []
    if not os.path.exists("Results"):
        print("Thu muc Results khong ton tai!")
        return []
    
    for file in os.listdir("Results"):
        if file.endswith(".npz"):
            # Parse tên file: {algorithm}_{embedding}.npz
            name = file.replace(".npz", "")
            parts = name.split("_")
            if len(parts) >= 2:
                embedding = parts[-1]  # TFIDF hoặc Word2Vec
                algorithm = "_".join(parts[:-1])  # LR, DNN, RF, etc.
            else:
                algorithm = name
                embedding = "Unknown"
            
            try:
                data = np.load(f"Results/{file}")
                model_data = {
                    "algorithm": algorithm,
                    "embedding": embedding,
                    "model_name": f"{algorithm}_{embedding}"
                }
                
                # Load các metrics
                for metric in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
                    if metric in data.files:
                        values = data[metric]
                        if len(values) > 0:
                            model_data[metric] = {
                                'mean': float(np.mean(values)),
                                'std': float(np.std(values)),
                                'values': values.tolist()
                            }
                
                results.append(model_data)
            except Exception as e:
                print(f"Lỗi khi load {file}: {e}")
    
    return results


def plot_comparison_bar_chart(results, save_path="Plots/comparison_bar.png"):
    """Vẽ bar chart so sánh các models"""
    if not results:
        print("Khong co du lieu de ve!")
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'auc']
    
    # Chuẩn bị dữ liệu
    model_names = [r['model_name'] for r in results]
    metric_data = {m: [] for m in metrics}
    
    for r in results:
        for m in metrics:
            if m in r:
                metric_data[m].append(r[m]['mean'])
            else:
                metric_data[m].append(0.0)
    
    # Vẽ biểu đồ
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = metric_data[metric]
        
        # Sắp xếp theo giá trị giảm dần
        sorted_data = sorted(zip(model_names, values), key=lambda x: x[1], reverse=True)
        sorted_names = [x[0] for x in sorted_data]
        sorted_values = [x[1] for x in sorted_data]
        
        bars = ax.bar(range(len(sorted_names)), sorted_values, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_title(f'{metric.upper()} Comparison', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.set_xticks(range(len(sorted_names)))
        ax.set_xticklabels(sorted_names, rotation=45, ha='right')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        # Thêm giá trị trên mỗi bar
        for i, v in enumerate(sorted_values):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Da luu: {save_path}")
    plt.close()


def plot_metrics_heatmap(results, save_path="Plots/metrics_heatmap.png"):
    """Vẽ heatmap so sánh tất cả metrics"""
    if not results:
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'auc']
    
    # Chuẩn bị dữ liệu
    model_names = [r['model_name'] for r in results]
    data_matrix = []
    
    for r in results:
        row = []
        for m in metrics:
            if m in r:
                row.append(r[m]['mean'])
            else:
                row.append(0.0)
        data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    # Vẽ heatmap
    plt.figure(figsize=(12, max(8, len(model_names) * 0.5)))
    sns.heatmap(
        data_matrix.T,
        xticklabels=model_names,
        yticklabels=[m.upper() for m in metrics],
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',
        cbar_kws={'label': 'Score'},
        linewidths=0.5,
        linecolor='gray'
    )
    plt.title('Metrics Heatmap Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Model', fontsize=12)
    plt.ylabel('Metric', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Da luu: {save_path}")
    plt.close()


def plot_boxplot_comparison(results, save_path="Plots/boxplot_comparison.png"):
    """Vẽ boxplot để xem phân bố của các metrics"""
    if not results:
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'auc']
    
    # Vẽ boxplot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Chuẩn bị dữ liệu
        data_for_plot = []
        labels = []
        
        for r in results:
            if metric in r and len(r[metric]['values']) > 0:
                data_for_plot.append(r[metric]['values'])
                labels.append(r['model_name'])
        
        if data_for_plot:
            bp = ax.boxplot(data_for_plot, tick_labels=labels, patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor('lightblue')
                patch.set_alpha(0.7)
            
            ax.set_title(f'{metric.upper()} Distribution', fontsize=14, fontweight='bold')
            ax.set_ylabel(metric.upper(), fontsize=12)
            ax.set_ylim([0, 1])
            ax.tick_params(axis='x', rotation=45)
            ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Da luu: {save_path}")
    plt.close()


def plot_embedding_comparison(results, save_path="Plots/embedding_comparison.png"):
    """So sánh hiệu quả của các embedding methods"""
    if not results:
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'auc']
    
    # Group theo embedding
    embedding_data = {}
    for r in results:
        emb = r['embedding']
        if emb not in embedding_data:
            embedding_data[emb] = {m: [] for m in metrics}
        
        for m in metrics:
            if m in r:
                embedding_data[emb][m].append(r[m]['mean'])
    
    # Tính mean cho mỗi embedding
    embedding_means = {}
    for emb, data in embedding_data.items():
        embedding_means[emb] = {m: np.mean(data[m]) if data[m] else 0.0 for m in metrics}
    
    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics))
    width = 0.35
    
    embeddings = list(embedding_means.keys())
    for i, emb in enumerate(embeddings):
        offset = (i - len(embeddings)/2 + 0.5) * width / len(embeddings)
        values = [embedding_means[emb][m] for m in metrics]
        ax.bar(x + offset, values, width/len(embeddings), label=emb, alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Embedding Methods Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim([0, 1])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Da luu: {save_path}")
    plt.close()


def create_summary_table(results, save_path="Plots/summary_table.txt"):
    """Tạo bảng tóm tắt kết quả"""
    if not results:
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'auc']
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("TOM TAT KET QUA CAC MODELS\n")
        f.write("=" * 80 + "\n\n")
        
        for r in sorted(results, key=lambda x: x['model_name']):
            f.write(f"\n{r['model_name']}:\n")
            f.write("-" * 80 + "\n")
            for metric in metrics:
                if metric in r:
                    mean_val = r[metric]['mean']
                    std_val = r[metric]['std']
                    f.write(f"  {metric.upper():12s}: {mean_val:.4f} ± {std_val:.4f}\n")
                else:
                    f.write(f"  {metric.upper():12s}: N/A\n")
            f.write("\n")
    
    print(f"Da luu: {save_path}")


def main():
    """Hàm chính"""
    import sys
    import io
    # Set UTF-8 encoding for output
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("=" * 60)
    print("VE DO THI SO SANH KET QUA CAC MODELS")
    print("=" * 60)
    
    print("\nDang load du lieu tu cac file .npz...")
    results = load_results_from_npz()
    
    if not results:
        print("Khong tim thay du lieu trong Results/*.npz!")
        print("Hay chay cac experiments truoc bang main.py")
        return
    
    print(f"Da load {len(results)} models")
    print(f"   Models: {', '.join([r['model_name'] for r in results])}")
    
    # Vẽ các biểu đồ
    print("\nDang ve bieu do...")
    plot_comparison_bar_chart(results)
    plot_metrics_heatmap(results)
    plot_embedding_comparison(results)
    plot_boxplot_comparison(results)
    
    # Tạo bảng tóm tắt
    print("\nDang tao bang tom tat...")
    create_summary_table(results)
    
    print("\n" + "=" * 60)
    print("HOAN TAT! Tat ca bieu do da duoc luu trong thu muc Plots/")
    print("=" * 60)


if __name__ == "__main__":
    main()
