"""
Bio-Scan AI — Visualization Module
تصور الصور الطبية ونتائج التشخيص باستخدام Matplotlib و Plotly
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # بدون واجهة رسومية (للخوادم)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import base64
from loguru import logger


# لوحة ألوان مخصصة للصور الطبية
MEDICAL_CMAP = LinearSegmentedColormap.from_list(
    'medical', ['#050a14', '#0a1628', '#00d4ff', '#7b2ff7', '#ff2d9b', '#ffffff']
)


def plot_volume_slices(
    volume: np.ndarray,
    title: str = "Medical Scan",
    n_slices: int = 9,
    save_path: str = None
) -> str:
    """
    عرض شرائح الصورة الطبية ثلاثية الأبعاد في شبكة منظمة.

    Args:
        volume:     مصفوفة NumPy ثلاثية الأبعاد (H, W, D)
        title:      عنوان الصورة
        n_slices:   عدد الشرائح للعرض
        save_path:  مسار حفظ الصورة (اختياري)

    Returns:
        صورة base64 للعرض في الويب
    """
    depth = volume.shape[2] if len(volume.shape) == 3 else volume.shape[0]
    indices = np.linspace(0, depth - 1, n_slices, dtype=int)

    cols = 3
    rows = (n_slices + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    fig.patch.set_facecolor('#050a14')
    fig.suptitle(title, color='#00d4ff', fontsize=14, fontweight='bold', y=1.01)

    axes = axes.flatten()
    for i, idx in enumerate(indices):
        ax = axes[i]
        ax.set_facecolor('#090f1e')
        if len(volume.shape) == 3:
            slice_img = volume[:, :, idx]
        else:
            slice_img = volume[idx]

        ax.imshow(slice_img, cmap=MEDICAL_CMAP, aspect='auto')
        ax.set_title(f'Slice {idx}', color='#7a8299', fontsize=9)
        ax.axis('off')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#050a14')
        logger.success(f"💾 تم حفظ الشرائح: {save_path}")

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#050a14')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return b64


def plot_prediction_gauge(
    probability_tumor: float,
    save_path: str = None
) -> go.Figure:
    """
    مقياس (Gauge) تفاعلي يعرض احتمال وجود ورم.

    Args:
        probability_tumor: احتمال وجود ورم (0.0 → 1.0)
        save_path:         مسار حفظ HTML (اختياري)

    Returns:
        كائن Figure من Plotly
    """
    pct = round(probability_tumor * 100, 1)
    color = (
        '#00e5a0' if probability_tumor < 0.4 else
        '#ffa502' if probability_tumor < 0.7 else
        '#ff4757'
    )
    label = (
        'طبيعي'         if probability_tumor < 0.4 else
        'مشبوه'         if probability_tumor < 0.7 else
        'ورم محتمل'
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        delta={'reference': 50, 'valueformat': '.1f'},
        number={'suffix': '%', 'font': {'size': 40, 'color': color}},
        title={'text': f"احتمال الورم — {label}", 'font': {'size': 16, 'color': '#e8eaf0'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#7a8299', 'tickfont': {'color': '#7a8299'}},
            'bar': {'color': color, 'thickness': 0.25},
            'bgcolor': '#090f1e',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 40],  'color': 'rgba(0,229,160,0.1)'},
                {'range': [40, 70], 'color': 'rgba(255,165,2,0.1)'},
                {'range': [70, 100],'color': 'rgba(255,71,87,0.1)'},
            ],
            'threshold': {
                'line': {'color': '#ffffff', 'width': 2},
                'thickness': 0.75,
                'value': pct
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor='#090f1e',
        plot_bgcolor='#090f1e',
        font={'family': 'Cairo, sans-serif', 'color': '#e8eaf0'},
        margin=dict(l=20, r=20, t=40, b=20),
        height=300
    )

    if save_path:
        fig.write_html(save_path)
        logger.success(f"💾 تم حفظ مخطط الاحتمال: {save_path}")

    return fig


def plot_radiomics_radar(features: dict, save_path: str = None) -> go.Figure:
    """
    مخطط Radar يعرض الخصائص الراديومية الرئيسية مقارنةً بالقيم الطبيعية.

    Args:
        features:  قاموس الخصائص الراديومية
        save_path: مسار حفظ HTML (اختياري)

    Returns:
        كائن Figure من Plotly
    """
    bio_keys = [k for k in features if k.startswith('bio_')][:6]
    if not bio_keys:
        bio_keys = list(features.keys())[:6]

    labels = [k.replace('bio_', '').replace('_', ' ').title() for k in bio_keys]
    values_patient = [min(abs(float(features[k])), 1.0) for k in bio_keys]
    values_normal  = [0.5] * len(bio_keys)  # قيم مرجعية طبيعية

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_patient + [values_patient[0]],
        theta=labels + [labels[0]],
        fill='toself',
        name='المريض',
        line_color='#00d4ff',
        fillcolor='rgba(0,212,255,0.15)'
    ))
    fig.add_trace(go.Scatterpolar(
        r=values_normal + [values_normal[0]],
        theta=labels + [labels[0]],
        fill='toself',
        name='طبيعي',
        line_color='#00e5a0',
        fillcolor='rgba(0,229,160,0.08)'
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='#090f1e',
            radialaxis=dict(visible=True, range=[0, 1], color='#7a8299', gridcolor='rgba(255,255,255,0.05)'),
            angularaxis=dict(color='#7a8299', gridcolor='rgba(255,255,255,0.05)')
        ),
        paper_bgcolor='#090f1e',
        plot_bgcolor='#090f1e',
        font={'family': 'Cairo, sans-serif', 'color': '#e8eaf0'},
        legend=dict(font=dict(color='#e8eaf0')),
        title=dict(text='الخصائص الراديومية — مقارنة بالطبيعي', font=dict(color='#00d4ff', size=14)),
        margin=dict(l=40, r=40, t=60, b=40),
        height=400
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_training_history(history: dict, save_path: str = None) -> go.Figure:
    """
    رسم منحنيات التدريب (Loss و AUC) للنموذج العميق.

    Args:
        history:   قاموس {'train_loss': [...], 'val_loss': [...], 'val_auc': [...]}
        save_path: مسار حفظ

    Returns:
        كائن Figure من Plotly
    """
    epochs = list(range(1, len(history['train_loss']) + 1))

    fig = make_subplots(rows=1, cols=2, subplot_titles=('خسارة التدريب', 'AUC-ROC التحقق'))

    fig.add_trace(go.Scatter(
        x=epochs, y=history['train_loss'], name='Train Loss',
        line=dict(color='#00d4ff', width=2)
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_loss'], name='Val Loss',
        line=dict(color='#7b2ff7', width=2, dash='dash')
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_auc'], name='Val AUC',
        line=dict(color='#00e5a0', width=2), fill='tozeroy',
        fillcolor='rgba(0,229,160,0.05)'
    ), row=1, col=2)

    fig.update_layout(
        paper_bgcolor='#090f1e', plot_bgcolor='#090f1e',
        font={'family': 'Cairo, sans-serif', 'color': '#e8eaf0'},
        legend=dict(font=dict(color='#e8eaf0')),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', color='#7a8299'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', color='#7a8299'),
        height=350
    )

    if save_path:
        fig.write_html(save_path)
        logger.success(f"💾 تم حفظ منحنيات التدريب: {save_path}")
    return fig
