# 011 — Троичные веса и управление вычислительным шагом / Ternary weights and step control

20.12.2026. Прототип и эксперимент; не доказательство ускорения произвольной LLM.

## Воспроизведение
[Код Python + C11/AVX2](../prototypes/ternary-step/ternary_step_bench.py) · [Исходные измерения JSON](../prototypes/ternary-step/ternary_step_results.json).
Linux x86-64 с AVX2/FMA, GCC, Python, numpy, torch, scikit-learn.
```bash
git clone https://github.com/denis-linux/ai-coprocessor.git
cd ai-coprocessor/prototypes/ternary-step
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch scikit-learn
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 ternary_step_bench.py
```
Скрипт обучает обе модели и компилирует C11-ядра во временную библиотеку. JSON перезаписывается при новом запуске; исходное измерение сохранено в истории Git. Зафиксированные версии зависимостей и обученные веса отдельно не сохранены. 
## Архитектура
Троичные веса -1,0,+1 хранятся в int8, масштаб на выходной нейрон. Активации uint8, AVX2 maddubs/madd. Контроллер блока из 32 активаций: -1 пропустить гарантированно нулевой вклад; 0 ожидать готовности; +1 выполнять. В последовательной сети состояние 0 не задействовано.
## Измерения
Xeon Platinum 8573C, один поток, GCC -O3 -mavx2 -mfma. MLP 64→256→128→10, sklearn digits, 1347 train/450 test, 70 эпох, seed 42. Медиана пяти повторных замеров, прогрев.
| Режим | Точность | мкс/изображение |
|---|---:|---:|
| FP32 | 98.00% | 3.782 |
| Ternary | 97.11% | 2.394 |
| Ternary + skip | 97.11% | 2.577 |
Ternary 1.58x против FP32. Веса 201728→50432 байт (4x, без bias/масштабов). Около 40% нулевых весов, 0% полностью нулевых блоков активаций; skip замедлил реальную MLP. Выходы dense/skip совпали побитно. C/Torch классы совпали, максимальная ошибка логитов 0.005876.
Синтетический слой 2048×2048:
| Нулевые блоки | FP32, мкс | Ternary, мкс | Skip, мкс | FP32/skip | Dense/skip |
|---|---:|---:|---:|---:|---:|
|0%|648.77|155.77|182.04|3.56|0.86|
|50%|653.24|156.31|135.77|4.81|1.15|
|75%|655.11|152.82|66.25|9.89|2.31|
Результаты синтетического слоя совпали побитно. Искусственно обнулённые блоки; 9.89x не ускорение целой сети.
## Следующие проверки
Обучать структурную разреженность активаций, выбирать dense/skip по стоимости, отдельно сравнивать с оптимизированными INT8/BitNet, проверять на Xeon E5-2697 v4 и настоящей LLM. Оценивать качество, задержку, память и энергию. Не считать скорость доказанной на других архитектурах. 
EN: Trained ternary-weight MLP with AVX2 inference is 1.58x faster than the experiment's FP32 kernel, at 97.11% vs 98% accuracy. Zero-block skipping slows this real MLP but accelerates an isolated synthetic layer with sufficient structured activation sparsity. Unknown/wait state is not exercised. Further validation against optimized baselines and LLMs required.
