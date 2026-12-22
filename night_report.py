"""Build a standalone local report from runs/history. No GPU or external libraries."""
from pathlib import Path
import html,json,time,sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/history')
names={'text':'纯文字 LoRA','real':'分层 Q + 拼音 + LoRA','random':'固定随机编码 + LoRA',
       'constant':'常量编码 + LoRA','flat':'单尺度 Q + 拼音 + LoRA','frozen':'分层 Q + 拼音，无 LoRA','notone':'拼音去声调 + LoRA'}
def fmt(v):return '—' if v is None else f'{v:.6f}'
def spark(vals):
    if not vals:return '—'
    lo=min(vals);hi=max(vals)
    points=' '.join(f'{i*148/max(1,len(vals)-1)+2:.1f},{32-28*(y-lo)/max(hi-lo,1e-7):.1f}' for i,y in enumerate(vals))
    return f'<svg viewBox="0 0 152 36" width="152" height="36"><title>{lo:.5f} – {hi:.5f}</title><polyline fill="none" stroke="#007f72" stroke-width="2" points="{points}"/></svg>'
page=['''<!doctype html><meta charset=utf-8><title>中文生成 · 实验进度</title><style>body{font:15px system-ui;color:#152f48;background:#f1f6fa;margin:3%}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #e5ebed;font-variant-numeric:tabular-nums}th{background:#13324b;color:white}b{color:#00756d}small{color:#48627a}</style><h1>中文生成 / 历史拼音消融</h1>''',
      f'<p>{time.strftime("%Y-%m-%d %H:%M:%S %Z")}　Qwen3-1.7B-Base　·　NLL 越低越好。小图各自缩放，仅看趋势。测试使用完整验证集选出的最佳轮次。</p>']
for data in ['zh','all']:
    for seed in ['42','43']:
        table=[]
        for key,name in names.items():
            p=root/f'{data}-{key}-{seed}'/'curve.jsonl'
            if not p.exists():continue
            rows=[]
            for line in p.read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass
            if not rows:continue
            last=rows[-1]
            vals=[r['dev'] for r in rows if 'dev' in r]
            train=spark([r['train_window'] for r in rows if 'train_window' in r])
            dev=spark([r['dev384'] for r in rows if 'dev384' in r])
            table.append(f'<tr><td>{html.escape(name)}</td><td>{last["step"]:,}</td><td>{last["tokens"]:,}</td><td>{train}</td><td>{dev}</td><td>{" / ".join(map(fmt,vals))}</td><td><b>{fmt(last.get("test"))}</b></td></tr>')
        if table:
            page.extend([f'<h2>{"14,000" if data=="zh" else "260,502"} 句训练　·　种子 {seed}</h2>',
            '<table><tr><th>模型</th><th>更新步</th><th>预测位置</th><th>训练窗口</th><th>固定验证 384 句</th><th>完整验证集 · 按轮</th><th>测试</th></tr>',*table,'</table>'])
page.append('<p>未出现测试分数表示尚无完整结果，请结合 GPU 日志确认运行状态。所有组只用文字预测损失，没有实测停顿、重音或生成质量评分。</p>')
tmp=root/'report.tmp'
tmp.write_text(''.join(page),encoding='utf8')
tmp.replace(root/'report.html')
