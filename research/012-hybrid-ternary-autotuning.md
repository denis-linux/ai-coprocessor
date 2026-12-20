# 012 — Hybrid ternary autotuning / Гибридный автотюнер
20.12.2026. Прототип продолжает [011](011-ternary-step-neural-network.md). Идея Дениса: не назначать троичную логику всей сети, а автоматически сравнивать варианты для каждого вычислительного шага и оставлять лучший при допустимом качестве.
[Самодостаточный скрипт](../prototypes/ternary-step/hybrid_ternary_autotuner.py), blob cd445eabe3b0746b2a042200c3cf2a3f93a84099 совпадает с локальным протестированным. [Все измерения в компактном JSON](../prototypes/ternary-step/hybrid_ternary_results_compact.json) (округлены).
Запуск в окружении с numpy, torch, scikit-learn, GCC:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 hybrid_ternary_autotuner.py --quick
```
Без --quick больше размеров и batch. --threads задаёт потоки Torch, собственные C-ядра однопоточные. --accuracy-budget 0.01 по умолчанию. --no-mlp только матричный бенчмарк. CUDA автоматически при доступности.
## Эксперимент
Xeon Platinum 8573C, один поток, Torch 2.10.0+cpu, AVX2/FMA, медиана трёх раундов. 18 комбинаций shape 128/512/2048, batch 1/16, 0/50/75% искусственно обнулённых 32-элементных блоков входа. 6 CPU-ядер: Torch FP32, Torch INT8, AVX2 INT8 dense/skip, AVX2 packed2 dense/skip. Все 108 результатов точно совпали с int32-эталоном. Packed2 хранит 4 веса/байт, 16x меньше FP32 только для массива весов; кодировка -1=00, 0=01, +1=10. Нулевые блоки пропускаются точно. FP32 — обычное представление, не 1-битная сеть. Все матричные ядра получают одинаковые троичные веса и целочисленные активации; не включены квантизация активаций, переносы, предварительная упаковка. 
| Размер, batch | Нулевые блоки | Победитель | FP32/победитель |
|---|---:|---|---:|
|512x512, 1|0%|AVX2 int8 dense|1.04x|
|512x512, 1|75%|AVX2 int8 skip|2.43x|
|2048x2048, 1|0%|AVX2 int8 dense|3.49x|
|2048x2048, 1|50%|AVX2 packed2 skip|5.34x|
|2048x2048, 1|75%|AVX2 packed2 skip|9.81x|
|2048x2048, 16|0%|Torch int8|2.31x|
Победители: Torch INT8 9/18, AVX2 int8 skip 5/18, AVX2 int8 dense 2/18, packed2 skip 2/18. Малые различия могут меняться при повторении. Никакого GPU в этой среде: CUDA FP32/FP16/INT8 реализованы через Torch, проверка доступности/точности автоматическая, реальные CUDA-замеры не выполнены, специального packed2 CUDA-ядра нет. Сравнение resident CPU/GPU не учитывает PCIe и не является оптимизатором смешанного размещения слоёв.
## Настоящая MLP
FP32 обучена на digits 1078 изображений, validation 359, test 360; 64→256→128→10. Post-training ternarization, 5 режимов/слой, всего 125, допустимы 5 при потере не более 1 п.п. на validation. Победитель выбирается по end-to-end времени, включая quant/dequant, только по validation; проверяется на test. 
| Режим | Test accuracy | мкс/изображение |
|---|---:|---:|
| FP32/FP32/FP32 | 348/360 = 96.67% | 3.79577 |
| Ternary/Ternary/Ternary | 341/360 = 94.72% | 2.09998 |
| FP32/Ternary-int8-dense/FP32 | 346/360 = 96.11% | 2.42699 |
Гибрид 1.564x, потеря 0.56 п.п. Validation 350/359 FP32 против 347/359 гибрид, потеря 0.84 п.п. Сравнение с собственным FP32 C/AVX2 для целой MLP, не оптимизированной LLM. Выбранные веса 103424 vs 201728 байт без масштабов/bias (теоретически 1.95x; сам бенчмарк хранит все представления). Результат маленькой MLP, не переносить автоматически на LLM. Результаты всех 125 кандидатов в JSON. Следующий шаг: RTX 3050, смешанное размещение с учётом переносов, проверка на реальной модели с оптимизированными CPU/GPU baseline, контроль качества и памяти. 
EN: automatic per-layer format selection with held-out quality constraint, 125 mixed-precision candidates and 108 exact CPU microbenchmarks. GPU backend included but untested; no claim of CUDA or LLM acceleration.