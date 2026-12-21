# PartPhy3D Studio

[**Try it online**](https://fanyizhi.github.io/PartPhy3D/#en) · [中文体验](https://fanyizhi.github.io/PartPhy3D/#zh) · [Download the standalone HTML](https://github.com/fanyizhi/PartPhy3D/raw/refs/heads/main/demo/index.html)

[![PartPhy3D Studio with the portable radio selected](preview.png)](https://fanyizhi.github.io/PartPhy3D/)

## Try a part edit

1. Select the claw hammer. Drag the model to rotate it and scroll to zoom.
2. Choose **Parts** and move the **Explode** slider. Select the head in the viewport.
3. Adjust its mass, change its color, or remove it. **Compare** shows the original and edited totals.
4. Export the current view as a transparent PNG or save the design settings as JSON.

All four objects are original procedural examples with manually assigned masses. The total adds up the parts still attached. A color change only affects the finish. The viewer includes no trained model, measurement data, or prediction service.

To work offline, download `index.html` and open it in a browser with WebGL 2 enabled. Everything is embedded, including Three.js r187 and its MIT license. Edits stay in the current tab until you reload it.

## 使用说明

选择木柄锤，切换到「部件」，拖动「分解视图」滑块，点选锤头。可以调整质量、改变颜色或拆下部件，再打开「编辑对比」查看变化。支持导出透明 PNG 和 JSON 参数。

四件示例的质量均由人工设定，总质量按保留部件相加。颜色只影响外观。页面不含训练权重、实测数据或预测服务。下载单个 `index.html` 后，用支持 WebGL 2 的浏览器即可离线打开。刷新前请导出需要保留的参数。
