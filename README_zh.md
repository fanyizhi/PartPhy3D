# PartPhy3D

多视角 VLM 与 Mesh 几何约束结合的部件物理推断、减面与编辑研究。

## PartPhy3D Studio 三维工作台

[**在线体验**](https://fanyizhi.github.io/PartPhy3D/#zh) · [English](https://fanyizhi.github.io/PartPhy3D/#en) · [离线版本](demo/)

试着拆下锤头、调整锤柄质量，再对比编辑前后的变化。台灯、收音机、圆凳和木柄锤均为程序生成的示例，质量由人工设定。所有操作在浏览器内完成。

[![工作台中的收音机、部件选择和质量编辑面板](demo/preview.png)](https://fanyizhi.github.io/PartPhy3D/#zh)

[最新图件](paper_assets/chaise_reference_20261111_final/README.md) ·
[实验结果](docs/results/chaise_reference_20261111_zh.md) ·
[方法与复现](docs/REFERENCE_MESH_STUDY_zh.md) ·
[服务器安装](docs/SERVER_SETUP_zh.md) · [数据准备](docs/DATA.md) · [English](README.md)

## 物理演示

### YCB 扫描锤的全程抛投

![MuJoCo 飞行姿态叠帧、质心与几何中心轨迹](paper_assets/gallery/flight_overlay.gif)

三组使用同一个扫描锤和起抛冲量。红色实线追踪质心，蓝色虚线追踪几何中心。各组展示至触地前。

[完整视频](paper_assets/gallery/flight_overlay.mp4) · [论文轨迹图](paper_assets/gallery/flight_overlay.pdf) · [Blender 近景与同步曲线](paper_assets/gallery/ycb_hammer_research.mp4) · [山毛榉实测荷载–位移图](paper_assets/gallery/measured_buckling.pdf)

### 材质编辑与抛物线运动

![MuJoCo 原生渲染及换材前后轨迹](paper_assets/gallery/mallet_material_edit.gif)

只替换锤头材质，重新积分总质量、质心和惯量后导出到 MuJoCo。两组受到相同冲量，由各自的质量和惯量决定离手速度与转动。

[视频](paper_assets/gallery/mallet_material_edit.mp4) · [论文图](paper_assets/gallery/mallet_material_edit.pdf) · [MuJoCo MJCF 场景](paper_assets/gallery/mallet_material_edit.xml)

### MuJoCo 质心与刚体轨迹

![木柄橡胶锤、同总质量对照及运动曲线](paper_assets/gallery/mallet_com.gif)

木柄和橡胶头的界面由解析算例给定。两组使用相同几何、总质量和铰链。彩色模型、质心标记与右侧轨迹游标同步。

[木柄锤视频](paper_assets/gallery/mallet_com.mp4) · [木柄锤论文图](paper_assets/gallery/mallet_com.pdf) · [ABO-500 沙发视频](paper_assets/gallery/sofa_com.mp4) · [沙发论文图](paper_assets/gallery/sofa_com.pdf)

### 靠枕下落与弹性接触

![ABO-500 cushion surface motion driven by MLS-MPM](paper_assets/gallery/cushion_motion.gif)

两列使用同一个 ABO-500 条纹靠枕重建网格。外表随 MLS-MPM 求解得到的织物粒子运动。左列用原始赋值，右列只将杨氏模量降至 25%。掉落段采用解析轨迹，接触段采用 MLS-MPM，按一倍位移慢放。该对象缺实拍运动真值。

[高清外观视频](paper_assets/gallery/cushion_motion.mp4) · [内部粒子动图](paper_assets/gallery/pillow_drop.gif) · [压缩曲线 PDF](paper_assets/gallery/pillow_drop.pdf)

### 紫花同风载刚度对照

![紫花刚度对照与同步尖端位移曲线](paper_assets/gallery/lavender_wind.gif)

同一网格和阵风，比较两档设定模量。降阶梁模态由 MuJoCo 求解，同视角视频由 Blender 4.3.2 渲染。

[Blender 视频](paper_assets/gallery/lavender_blender.mp4) · [论文图 PDF](paper_assets/gallery/lavender_wind.pdf)

### 遮阳棚受阵风时的响应

![ABO-500 遮阳棚风载响应](paper_assets/gallery/canopy_wind.gif)

织物赋值进入降阶膜模型。支架保持固定，载荷与计算位移使用同一时间轴。

[高清视频](paper_assets/gallery/canopy_wind.mp4) · [论文图 PDF](paper_assets/gallery/canopy_wind.pdf)

### 空间物性图

![ABO 物体同视角原图、材料、摩擦、杨氏模量和密度](paper_assets/gallery/surface_priors.png)

摩擦、杨氏模量和密度来自材料先验。灰色表示缺少赋值。摩擦先验以干燥不锈钢滑块为接触条件。

[属性图 PDF](paper_assets/gallery/surface_priors.pdf)

## 运行

```bash
python -m pip install -e ".[study]"
python scripts/run_reference_mesh_study.py prepare --output outputs/reference
python scripts/run_reference_mesh_study.py infer --output outputs/reference
python scripts/run_reference_mesh_study.py evaluate --output outputs/reference
python scripts/run_reference_mesh_study.py figures --output outputs/reference
```

VLM 推理另需 GPU、模型权重与训练依赖，配置见服务器安装说明。
`all` 顺序运行四步；`--resume` 复用已完成阶段；图件默认保存在实验目录内。

## 文件结构

- `src/tactile3d/`：推理、几何、物理和编辑模块。
- `scripts/run_reference_mesh_study.py`：当前实验的统一入口。
- `configs/`、`tests/`：配置与验证。
- `paper_assets/chaise_reference_20261111_final/`：最新结果图和源数据。
- `docs/`：方法、数据、复现及历史文字记录。

数据集图片、参考模型、模型权重和中间产物保存在本地，不随 Git 克隆分发。
当前图件来自参考几何开发实验。[新版整物体减面对照](docs/baseline_mapping.md#vlm-construction-and-component-support-integration-2026-11-12)
使用部件补全物理域；早期图件的质量矩范围为四条木腿，各图分别注明。

代码采用 MIT 许可；数据和第三方组件遵循各自许可，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
