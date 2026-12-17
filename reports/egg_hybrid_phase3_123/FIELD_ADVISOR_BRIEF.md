# Egg 3D Waterflood (Phase 3 Hybrid) 矿场注水智能诊断与配注建议简报（3600 天）

## 一、全场开发现状与混合代理可信度
- **核心生产与效益指标**：`Egg_Hybrid_Opt_NPV_MUSD` = **42.286**，`Egg_Hybrid_Early_Max_WCT` = **0.8442**，`2D_Transfer_Gap_Reduction_MUSD` = **1.004 -> 0.482**
- **Hybrid GPSNet 代理盲测精度**：`Blind_EnOpt_Pure_FOPR_RMSE` = **22.23**，`Blind_EnOpt_Hybrid_FOPR_RMSE` = **21.82**，`Blind_EnOpt_Pure_FWCT_RMSE` = **0.1073**，`Blind_EnOpt_Hybrid_FWCT_RMSE` = **0.109**

## 二、主力连通与水窜通道诊断
- edge=Edge_13 (INJECT7->PROD4)，dNPV_dlnT_MUSD=-1.543，cum_water_m3=176214.3，role=Thief / Profile-Control Target
- edge=Edge_08 (INJECT4->PROD4)，dNPV_dlnT_MUSD=-0.867，cum_water_m3=0.0，role=Thief / Profile-Control Target
- edge=Edge_03 (INJECT3->PROD1)，dNPV_dlnT_MUSD=-0.413，cum_water_m3=216552.8，role=Thief / Profile-Control Target
- edge=Edge_07 (INJECT4->PROD3)，dNPV_dlnT_MUSD=0.941，cum_water_m3=0.0，role=Beneficial Oil-Sweep Channel
- edge=Edge_12 (INJECT7->PROD3)，dNPV_dlnT_MUSD=1.632，cum_water_m3=0.0，role=Beneficial Oil-Sweep Channel

## 三、残差异常雷达实时告警
共检测到 **10** 段持续性物理残差异常（其中高危 `6` 段）：
- **[HIGH] PROD2**（producer，通道 `qW / WCT`，`210–420 天`）：峰值标准化残差 `|z| = 15.18`，平均偏差 `+53.15 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[HIGH] PROD3**（producer，通道 `qW / WCT`，`450–2040 天`）：峰值标准化残差 `|z| = 12.76`，平均偏差 `+36.57 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[HIGH] INJECT5**（injector，通道 `BHP`，`1740–2280 天`）：峰值标准化残差 `|z| = 12.01`，平均偏差 `+29.91 bar` -> 判定成因：**井筒堵塞 / 近井表皮污染伤害**。
- **[HIGH] PROD2**（producer，通道 `qO / qW`，`2640–3600 天`）：峰值标准化残差 `|z| = 11.02`，平均偏差 `+16.67 m3/d` -> 判定成因：**井筒堵塞 / 近井表皮污染伤害**。
- **[HIGH] PROD3**（producer，通道 `qW / WCT`，`2730–3210 天`）：峰值标准化残差 `|z| = 10.39`，平均偏差 `+12.85 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[HIGH] PROD2**（producer，通道 `qW / WCT`，`2130–2580 天`）：峰值标准化残差 `|z| = 7.94`，平均偏差 `+7.60 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[MEDIUM] PROD1**（producer，通道 `qW / WCT`，`930–1020 天`）：峰值标准化残差 `|z| = 4.18`，平均偏差 `+1.99 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[MEDIUM] PROD3**（producer，通道 `qO / qW`，`3390–3600 天`）：峰值标准化残差 `|z| = 3.89`，平均偏差 `+4.70 m3/d` -> 判定成因：**非物理模型假设漂移异常**。
- **[MEDIUM] PROD2**（producer，通道 `qW / WCT`，`510–600 天`）：峰值标准化残差 `|z| = 3.57`，平均偏差 `+33.69 m3/d` -> 判定成因：**高渗通道突发水窜 / 含水激增**。
- **[MEDIUM] PROD1**（producer，通道 `qO`，`240–300 天`）：峰值标准化残差 `|z| = 3.51`，平均偏差 `+27.28 m3/d` -> 判定成因：**产油异常抬升 / 储层导流改善**。

## 四、可执行配注与措施建议
1. 针对 PROD3 约 1500–2040 天突发高渗水窜告警，建议下调南翼主力通道上游 INJECT7/INJECT6 配注并对 Edge_13/Edge_08 评估凝胶调剖；
2. 针对 INJECT5 约 1800–2340 天注水压升表皮污染告警，建议安排酸化解堵增注并同步更新 GPSNet 井指数参数；
3. 保持 Hybrid 可微残差伴随优化推荐方案，将 5 年内综合含水严控在 0.85 红线以下。
