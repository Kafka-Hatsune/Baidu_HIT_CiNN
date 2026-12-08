"""Regenerate this model's report from raw artifacts; requires NumPy and matplotlib."""
import json
from pathlib import Path
import numpy as np
import compare

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
NAME = 'YOLO11-n detection'
a, b = RESULTS/'metax-c500', RESULTS/'a100'
for mode in ('dynamic','cinn'):
    for task in ('train','infer'):
        launch=json.loads((a/f'{mode}-{task}'/'launch.json').read_text())
        assert launch['environment']['MCDNN_TF32_OVERRIDE']=='0', 'Formal MetaX results require mcDNN FP32'

pairs = [('MetaX Dyn / CINN', a, 'dynamic', a, 'cinn'),
         ('A100 Dyn / CINN', b, 'dynamic', b, 'cinn'),
         ('MetaX / A100 Dyn', a, 'dynamic', b, 'dynamic'),
         ('MetaX / A100 CINN', a, 'cinn', b, 'cinn')]
report = {label: {task: compare.compare(ra, ma, rb, mb, task) for task in ('train','infer')}
          for label, ra, ma, rb, mb in pairs}
(RESULTS/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
records = {(platform,mode): compare.read_training(RESULTS/platform,mode)[0]
           for platform in ('metax-c500','a100') for mode in ('dynamic','cinn')}
def number(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'
def pct(value):
    return '—' if value is None else number(100*value,5)+'%'
def verdict(value):
    return 'PASS' if value else 'FAIL'
def loss(record):
    if record.get('complete',True):
        return number(record['loss_last'],8)
    kind='NaN' if 'nan' in record['failure']['error'].lower() else '失败'
    return f'{kind}（step {len(record["losses"])} 中止）'
training_ok=all(value['train']['trajectory_allclose'] for value in report.values())
inference_ok=all(value['infer']['dense_allclose'] and value['infer'].get('nms_allclose',True) for value in report.values())
text = [f'# {NAME}: A100 / MetaX 对照', '',
        f'**训练：{verdict(training_ok)}；推理：{verdict(inference_ok)}。** 判定覆盖模式内及跨平台的全部比较。', '',
        'FP32；两端 Paddle BLAS/DNN TF32 均显式关闭并读回核验，MetaX 另外设置 `MCDNN_TF32_OVERRIDE=0`。训练 batch=4，5 步预热 + 500 步计时；推理 batch=1，10 次预热 + 200 次计时。耗时为同步计时中位数，提升比例为 `(Dyn/CINN−1)×100%`。', '',
        '| 模型 | MetaX Dyn Loss | MetaX CINN Loss | NV Dyn Loss | NV CINN Loss |',
        '| --- | ---: | ---: | ---: | ---: |',
        '| '+NAME+' | '+' | '.join(loss(records[(p,m)]) for p in ('metax-c500','a100') for m in ('dynamic','cinn'))+' |', '',
        '| 平台 | 推理 Dyn ms | 推理 CINN ms | 推理提升 | 训练 Dyn FPS | 训练 CINN FPS | 训练提升 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for platform,label in [('metax-c500','MetaX'),('a100','A100')]:
    i,t=report[label+' Dyn / CINN']['infer'],report[label+' Dyn / CINN']['train']
    text.append(f'| {label} | {number(i["a_median_ms"])} | {number(i["b_median_ms"])} | {number(i["speedup_pct"],2)}% | {number(t["a_fps"],3)} | {number(t["b_fps"],3)} | '+('—' if t['speedup_pct'] is None else number(t['speedup_pct'],2)+'%')+' |')
if not training_ok:
    text += ['', '训练精度未通过的已完成任务，其 FPS 仅用于排障参考，不视为精度通过后的加速收益。']
text += ['', 'Loss 相对误差以比较右侧的值为分母。训练核验全部 505 步，阈值 `atol=1e-3, rtol=1%`；推理核验 4 张留出图的完整输出，阈值 `atol=rtol=1e-4`。中止的训练只比较已完成的共同前缀，并明确判为失败，不计算其训练吞吐。', '',
         '推理逐元素比较 scores/distances，并对 NMS 全部检测框按类别、分数和坐标容差做一对一匹配，允许行序不同。主输出误差列为 scores 的最大绝对差；distances 误差另见 JSON。', '',
         '| 比较 | 末步 Loss 相对误差 | 最大单步相对误差 | 超阈值 / 已比较步数 | 训练轨迹 | 推理主输出最大绝对差 | 密集输出 | NMS 匹配 |',
         '| --- | ---: | ---: | ---: | --- | ---: | --- | --- |']
for label,r in report.items():
    t,i=r['train'],r['infer']
    text.append(f'| {label} | {pct(t["final_relative_error"])} | {pct(t["max_step_relative_error"])} | {len(t["failed_steps"])} / {t.get("steps_compared",505)} | {verdict(t["trajectory_allclose"])} | {i["max_abs_error"]:.9g} | {verdict(i["dense_allclose"])} | {verdict(i["nms_allclose"])} |')
text += ['', '## 复核与原始记录', '',
         '- [完整比较数据](comparison.json)：逐步误差、超阈值步号、每个输出的误差和匹配结果。',
         '- [MetaX 原始记录](metax-c500/) / [A100 原始记录](a100/)：完整 run.log、exit_code、run.json、steps.jsonl、metrics.json 和推理 outputs.npz。失败任务保留 failure.json 与中止前的记录。',
         '- `default-math/` 保留最初仅设置 NVIDIA_TF32_OVERRIDE 的数据；MetaX 的 `paddle-flags-only/` 保留已关 Paddle TF32、尚未关 mcDNN TF32 的第二轮数据。历史轮次不混入上表。',
         '- [运行入口和模型范围](../run_model.md)。执行 `python render_report.py` 重新核验并生成本报告。',
         '- [独立 BCE 诊断](metax-c500/bce-isolation/README.md)：此诊断不能代替整网训练成功。', '',
         '训练使用原始 TaskAlignedAssigner 与 BCE/CIoU/DFL，真实 COCO128 子集的 20 张图循环训练，另 4 张图用于推理。本次是数值回归测试，不代表全量 COCO mAP。', '',
         'A100 使用 Paddle `3.5.0.dev20261116+10a99906f58`，MetaX 使用 `3.5.0.dev20261127+a5742fbc676`，完整版本标识见每次运行的 run.json。跨平台误差同时包含框架版本和硬件实现差异。性能为一次进程内 500/200 个稳态样本的中位数；未锁 GPU 时钟，也未做多进程重复采样。', '',
         '正式 MetaX 使用提交 `ced2e3f` 的 shell 入口，`launch.json` 记录了 mcDNN 开关。正式 A100 已在 `732b8a2` 完成，使用与 MetaX 字节一致的 run_model.py；后来新增的 mcDNN 开关不作用于 CUDA。A100 不伪造补写 launch.json，原始启动环境见 run.json。', '',
         '![All training steps and relative errors](loss-curves.svg)', '']
(RESULTS/'README.md').write_text('\n'.join(text))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
for platform,color in [('metax-c500','#1971c2'),('a100','#d9480f')]:
    for mode,style in [('dynamic','-'),('cinn','--')]:
        record=records[(platform,mode)]
        y=np.asarray(record['losses'])
        axes[0].plot(np.arange(len(y)),y,label=f'{platform} {mode}',color=color,ls=style,linewidth=.8,alpha=.8)
        if not record.get('complete',True):
            axes[0].axvline(len(y),color=color,linestyle=':',label=f'{platform} {mode} stopped')
for label,ra,ma,rb,mb in pairs:
    x=np.asarray(records[(ra.name,ma)]['losses']); y=np.asarray(records[(rb.name,mb)]['losses'])
    count=min(len(x),len(y)); x,y=x[:count],y[:count]
    relative=np.abs(x-y)/np.maximum(np.abs(y),1e-12)
    axes[1].plot(np.maximum(relative,1e-9),label=label,linewidth=.8,alpha=.8)
axes[0].set(title=NAME+' — every recorded training step',ylabel='Loss')
axes[1].set(xlabel='Step (0–504; first 5 are timing warmup)',ylabel='Relative loss difference (floor 1e-9)',yscale='log',xlim=(0,504))
axes[1].axhline(.01,color='#333333',linestyle=':',label='1% reference (test also uses atol=0.001)')
for ax in axes:
    ax.grid(alpha=.2); ax.legend(loc='upper right',ncol=2,fontsize=8)
fig.savefig(RESULTS/'loss-curves.svg')
print('\n'.join(text))
