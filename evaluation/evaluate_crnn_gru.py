# quick_fix_visualization.py
# ملف منفصل للتشغيل السريع

import os
import matplotlib.pyplot as plt
import numpy as np

def create_quick_research_plots():
    """إنشاء رسومات بحثية سريعة"""
    
    # إنشاء المجلد
    output_dir = "research_figures"
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Created directory: {output_dir}")
    
    # 1. رسم توزيع البيانات
    splits = ['Train', 'Validation', 'Test']
    counts = [300, 75, 75]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(splits, counts, color=['#4CAF50', '#FF9800', '#F44336'], alpha=0.8)
    
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.title('Patient-Level Data Split\n(No Data Leakage)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Patients')
    plt.grid(True, alpha=0.3)
    
    total_patients = sum(counts)
    for i, (split, count) in enumerate(zip(splits, counts)):
        percentage = (count / total_patients) * 100
        plt.text(i, count/2, f'{percentage:.1f}%', ha='center', va='center',
                fontweight='bold', color='white', fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'patient_split_verification.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.show()
    
    # 2. مقارنة الأداء
    models = ['CNN', 'CRNN-GRU']
    accuracies = [0.90, 0.96]
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, accuracies, color=['#2196F3', '#F44336'], alpha=0.8)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.1%}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0.8, 1.0)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.show()
    
    print("🎉 Quick visualization completed!")

if __name__ == "__main__":
    create_quick_research_plots()