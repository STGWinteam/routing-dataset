# Как всё это работает: от карты и сообщения до дообученной модели

Это личный учебный гид. Цель — спокойно объяснить весь путь: как из случайного графа получается карта, как из выгрузки OpenStreetMap (OSM) получается российский срез, как устроена запись в `dataset.jsonl`, почему маршрутизатор честно называет свой план «выполнимым», но не «оптимальным», и наконец как локальная модель Qwen3-VL учится через MLX. Английские термины я оставляю, но при первом упоминании даю русское пояснение: fine-tuning — дообучение, adapter — маленький набор добавленных весов, inference — получение ответа моделью, holdout — запечатанная проверочная часть, ground truth — эталонная разметка, token — кусочек текста, который модель предсказывает по одному.

Все ссылки ниже — на файлы этого проекта.

## 0. Куда смотреть

- Генераторы и логика: [`../src/generate.py`](../src/generate.py) (синтетика и отрисовка), [`../src/irregular_graph.py`](../src/irregular_graph.py) (нерегулярные сети), [`../src/osm_stage.py`](../src/osm_stage.py) (OSM), [`../src/routing.py`](../src/routing.py) (планирование), [`../src/stress_stage.py`](../src/stress_stage.py), [`../src/adaptive_stage.py`](../src/adaptive_stage.py), [`../src/contrast_stage.py`](../src/contrast_stage.py) и [`../src/evaluate.py`](../src/evaluate.py) (оценка и экспорт SFT).
- Данные: [`../data/labelled_demo/`](../data/labelled_demo/), [`../data/osm_labelled_demo/`](../data/osm_labelled_demo/), [`../data/contrast_gen3/`](../data/contrast_gen3/), [`../data/osm_independent/`](../data/osm_independent/).
- Результаты и отчёты: [`../results/baseline/reproducibility.md`](../results/baseline/reproducibility.md), [`../results/qlora/reproducibility.md`](../results/qlora/reproducibility.md), [`../results/labelled_benchmark/reproducibility.md`](../results/labelled_benchmark/reproducibility.md), [`../results/adaptive/FINAL_SUMMARY.md`](../results/adaptive/FINAL_SUMMARY.md), [`../results/gen3/synthetic_comparison.md`](../results/gen3/synthetic_comparison.md), [`../results/gen3/osm_comparison.md`](../results/gen3/osm_comparison.md), [`../results/visual_diagnostic/README.md`](../results/visual_diagnostic/README.md).
- Общая инструкция по запуску: [`../README.md`](../README.md).

## 1. Один пример, который всё связывает: `contrast-g3-t-001`

Возьмём настоящую группу из [`../data/contrast_gen3/train_contrast/dataset.jsonl`](../data/contrast_gen3/train_contrast/dataset.jsonl) и её [`manifest.json`](../data/contrast_gen3/train_contrast/manifest.json). В манифесте для `district_id = contrast-g3-t-001` записано:

- `closed_edge = "e02"`, `shifted_edge = "e04"`, `shared_node = "D"`, `layout_type = "irregular"`, `consequence_type = "contrasting"`.
- `effect_closed`: `missed_orders = 0`, `disconnected = 0`, `gold_feasible = true`, `gold_all_served = true`, `replan_travel_minutes = 495`.
- `effect_shifted`: `missed_orders = 2`, `disconnected = 0`, `gold_feasible = true`, `gold_all_served = true`, `replan_travel_minutes = 538`.
- `missed_gap = 2`.

В базовом графе этой группы 29 рёбер и 27 заказов. Ключевые ребра: `e01 = A–B (17 мин)`, `e02 = B–C (10 мин)`, `e03 = B–G (9 мин)`, `e04 = C–D (10 мин)`, `e05 = C–H (11 мин)`, `e06 = D–E (23 мин)`. То есть `e02` и `e04` — соседние рёбра, они действительно делят вершину `C`; поле `shared_node = "D"` в манифесте — вводящее в заблуждение служебное поле `find_pair`: код вычисляет его из конца `edge_a`, а не из проверенной общей вершины, поэтому для пары `e02 = B–C` и `e04 = C–D` фактический общий конец — `C`, а не `D`. Это не утверждение, что вершина `C` исчезла. Заказы распределены по узлам `A..T`, временные окна сжаты до 60–180 минут (`SLACK_MIN_MINUTES`/`SLACK_MAX_MINUTES` в [`../src/contrast_stage.py`](../src/contrast_stage.py)); курьеров четыре (`k01..k04`).

Четыре варианта одной сцены (`base`, `road`, `road_shift`, `deadline`) имеют **одинаковое** поле `scenario`:

- `base`: `target = {"closed_edges": [], "deadline_updates": {}}`;
- `road`: закрыто только `e02` (B–C), и это видно **только на PNG**; текст инструкции побайтово тот же;
- `road_shift`: закрыто только `e04` (C–D), базовая карта и инструкция те же, перенесена только красная метка;
- `deadline`: PNG побайтово равен `base`, в тексте сообщается `o23 → 635 минут (10:35)`.

Вот и весь контраст: одна и та же карта, один и тот же текст, метка сдвинута на соседнее ребро. Числа `missed_orders = 0` и `2` в манифесте — это пропущенные окна **неизменённого базового плана**, заново оценённого на truth-графе с соответствующим закрытием; это не «2 опоздания в gold-переплане». Оба gold-переплана с учётом истинного закрытия выполнимы и обслуживают все заказы (`gold_feasible = true`, `gold_all_served = true`), различается только пробег — 495 и 538 минут. Это свойство генератора и сцены, **не** оценка модели. Гипотеза (не измерение): модель может разобрать красный крест, но не номер ребра и выдать корректный JSON с неверным ребром — `e04` вместо `e02`; ответ про `e04` не совпадает с правильным ответом про `e02`, это другое ребро. Проверять это нужно отдельным согласованным обучением, и в Gen3 как раз сделаны две такие ветви (раздел 8).

## 2. Как строится граф: регулярная сетка и нерегулярная геометрия

Базовый генератор [`generate.build_graph`](../src/generate.py) делает регулярную решётку 4–5 × 4–5: узлы расставляются по сетке с лёгким джиттером (`rng.uniform(-16,16)` по X и `(-14,14)` по Y), к горизонтальным и вертикальным рёбрам добавляются редкие диагонали (вероятность `0.28`). Время ребра — `max(3, round(пиксельная_длина / 24))` минут. Закрывают одно из четырёх самых длинных рёбер, срок одного заказа сдвигают на 45–90 минут вниз, но не раньше `earliest`.

Для Gen3 подключён [`../src/irregular_graph.py`](../src/irregular_graph.py). Там геометрия намеренно «не как линейка»: координаты линий сетки монотонные, но неравномерные (`_axis_positions`), добавляется косой срез (`shear`) и локальный джиттер, затем остов (spanning tree): рёбра решётки перемешиваются (`rng.shuffle`) и добавляются через DSU/union-find, если соединяют разные компоненты; это случайный порядок, а не минимизация веса; плюс часть возвращённых связей (0.58) и по одной диагонали на клетку (0.34). Несколько концов рёбер смещаются, образуя короткие подъезды (`_short_accesses`). Есть защита `MIN_SEPARATION = 46 px` и до 12 попыток уложиться в поле карты; если не получается — откат к нулевому джиттеру. Контракт тот же: `nodes = [{id,col,row,px,py}]`, `edges = [{id,u,v,minutes}]`. Зачем это нужно: регулярная сетка позволяет модели «угадать» ребро по счёту; нерегулярная — нет. В `contrast-g3-t-001` как раз `layout_type = "irregular"`.

## 3. Рендерер и визуальные дефекты, включая Самару

Карту рисует [`generate.render_map`](../src/generate.py) через Pillow: серые линии дорог, числа посередине — минуты, синие маркеры курьеров, оранжевые ромбы заказов, синие буквы узлов, внизу легенда. Закрытие — это **единственное** визуальное отличие `road` от `base`: красный пунктир, красный крест и подпись «ЗАКРЫТО» прямо на ребре. Легенда во всех вариантах одинакова, поэтому `base` и `deadline` получаются побайтово идентичными PNG — это проверяется в `validate_dataset`.

Режим `label_edge_ids=True` и масштаб полотна 1.5 применяются уже в adaptive-генерации ([`../results/adaptive/generator-report.md`](../results/adaptive/generator-report.md)); в Gen3 он сохранён: у каждого ребра у одного конца рисуется светло-жёлтая плашка с ID (`e01`, `e02`, …). Число посередине — минуты, **не** ID. Плашки рисуются поверх красного креста, чтобы ID закрытого ребра оставался читаемым; их положение детерминировано и одинаково в `base` и `road`.

**Старая ловушка со скрытыми ID.** В первой диагностике ([`../results/visual_diagnostic/README.md`](../results/visual_diagnostic/README.md)) ID рёбер на карте вообще не печатались — видны были только буквы узлов и подпись «ЗАКРЫТО». Модель отвечала `eNN`, `e11`, `em1` и т.п.; точное совпадение ID было 0/2 даже там, где присутствие закрытия определялось верно. Это не «глупость модели», а отсутствие информации на входе: номер ребра приходилось бы реконструировать по порядку генерации рёбер. Отсюда и появились светло-жёлтые плашки с ID — ещё до Gen3, в adaptive-генерации.

**Второй дефект — красный текст легенды.** В полноразмерных картах строка легенды «Красный пунктир и крест — закрытая дорога» сама красная, и модель принимала её за закрытие. В той же диагностике на 6 val-изображениях: base/full дал presence 2/6 и 4 ложных срабатывания на 4 негативных строках; после обрезки карты (исключаем легенду) и явного указания в промпте, что красный в легенде — не дорога, адаптер дал presence 6/6 и 0 ложных срабатываний. Но точный ID всё равно 0/2 — снова скрытые ID. Вывод: crop убирает ложные срабатывания, а подписи ID нужны отдельно. Маленький n — не обобщать.

**Про Самару.** `Samara` — один из восьми новых городов независимого OSM-набора ([`../data/osm_independent/PROVENANCE.json`](../data/osm_independent/PROVENANCE.json): Екатеринбург, Нижний Новгород, Новосибирск, Пермь, Челябинск, Самара, Ростов-на-Дону, Уфа). В репозитории нет отдельного отчёта «дефект Самары»; не буду выдумывать. Что реально проверено: на таких срезах реальной геометрии времени рёбер часто равны 1 минуте, сеть плотная, и растровые артефакты (плотные подписи, пересечение метки с легендой, перекрытие плашки) — обычное дело. При визуальном просмотре PNG Самары (`osm-samara-road.png`) в центре карты действительно видно перекрытие светло-жёлтых плашек ID, подписей узлов и красной метки — это наблюдение, а не доказательство того, что именно оно вызвало ошибку модели. Гипотеза: метка рядом с плотным пучком рёбер может быть принята за закрытое другое ребро; в адаптивном генераторе для такой проверки заведена ось «визуальная сложность».

## 4. Как разбираются, фильтруются и атрибутируются выгрузки OSM

[`../src/osm_stage.py`](../src/osm_stage.py) — самостоятельный модуль: он не трогает `generate.py`, а переиспользует его `render_map`, `instruction_text`, `validate_dataset`, `build_orders`, `build_vehicles`.

1. **Парсинг.** Три импортёра: `parse_osm_xml` (OSM XML API), `parse_geojson` (LineString features, координаты схлопываются в узлы с точностью 7 знаков), `parse_overpass_json` (elements типа node/way, geometry или refs). `load_raw` выбирает формат по расширению и содержимому; все три возвращают `{kind, path, sha256, nodes, ways, bounds, counts, root_info}`.
2. **Фильтрация дорог.** `way_allowed` пропускает только `highway` из фиксированного набора (`motorway … service, road`), исключает `access/motor_vehicle/vehicle = no/private/restricted/customers/destination`, исключает `oneway = yes/1/true/-1/reverse`; `service` — только при `--include-service`. Поворотные ограничения не моделируются.
3. **Атрибуция времени.** `speed_for`: сначала правдоподобный `maxspeed` (5–120), иначе скорость класса (`DEFAULT_SPEED_KMH`). Длина — `haversine_m`. Минуты = `max(1, min(60, int(round(meters / (speed_kmh*1000/60)))))`: целые минуты, 1..60. Трафика и зависимости от времени суток нет.
4. **Срез.** Старт — узел с максимальной степенью (tie-break по id). Берём узлы в радиусе `--crop-radius-m` (по умолчанию 220 м), до `--max-nodes` (60), оставляем связную компоненту, induced-рёбра, урезаем до `--max-edges` (260), схлопывая параллельные way до самого быстрого. Проверка `RUSSIA_BBOX = (19, 41, 180, 82)` — только Россия. Локальная равномерноугольная проекция с сохранением пропорций, север наверх; узлы получают метки `A..Z, AA..`.
5. **Атрибуция данных.** `ATTRIBUTION.txt`, `PROVENANCE.json` и `manifest.json` хранят «© OpenStreetMap contributors», ODbL 1.0, URL и sha256 каждой выгрузки. Производные PNG/граф обязаны сохранять атрибуцию. Заказы, курьеры, окна, закрытия и сдвиги сроков — синтетические; реальных клиентов и операционных данных перевозчиков нет.

Старый OSM-холдаут — 4 area × 3 = 12 строк: Москва (два среза), Санкт-Петербург, Казань. Независимый набор — 8 городов × 3 = 24 строки, с тем же протоколом и `--seed 20261128`; bbox-ы не пересекаются, префиксы ID разные. Обучение на OSM-строках не проводилось ни в одном поколении.

## 5. Запись `dataset.jsonl` и роли файлов

Строка ([`../data/contrast_gen3/train_contrast/dataset.jsonl`](../data/contrast_gen3/train_contrast/dataset.jsonl)) — это девять полей: `id`, `district_id`, `pair_id`, `variant`, `split`, `image`, `instruction`, `target`, `scenario`. Внутри группы `pair_id` общий, `split` один на все варианты, `scenario` тождественно.

- **Входы модели:** только `image` (относительный путь к PNG) и `instruction` (русский текст задания + требуемый JSON-ответ).
- **Разметка:** `target = {closed_edges: [str], deadline_updates: {order_id: минуты}}`. Он нужен только на этапе обучения как эталонный assistant-ответ и при оценке как gold.
- **Метаданные:** `scenario = {edges, orders, vehicles}`. В модель **не** подаётся; используется `routing.py` как ground truth для пересчёта плана. Это и есть защита от утечки: `scenario` хранит исходные сроки до изменения во всех трёх вариантах, иначе предсказание получило бы ответ из оракула.

«Одно изменение на пример» — ключевое правило: `base` — без изменений; `road` — только закрытие, переданное картинкой; `deadline` — только сдвиг срока, переданный текстом; в Gen3 добавляется `road_shift` — та же метка на соседнем ребре. Доступ к `target` есть **только при обучении/оценке**: во время inference модель видит картинку и инструкцию и больше ничего. Это же относится к SFT-экспорту: `evaluate.py export-sft` пишет строки `{images: [...], messages: [{role:user,...},{role:assistant,...}]}` и явно не экспортирует `scenario`.

Роли файлов по каталогам: `dataset.jsonl` — строки; `manifest.json` — параметры, квоты, per-group метаданные; `images/` — PNG; `validation_stats.json` / `selection_stats.json` — проверки и отбор; `generation_report.json` (Gen3) — сводка генерации; `sft_train/train.jsonl` — экспорт для mlx-vlm; `adapters/*.safetensors` — веса адаптеров; `progress.jsonl` — кривая обучения; `<phase>_raw.jsonl` — сырые ответы модели; `<phase>_infer_info.json` — конфигурация инференса; `<phase>_score.json` и `<phase>_details.jsonl` — метрики и построчные вердикты; `<phase>_structured.jsonl` — разобранные ответы; `run_log.txt`/`gen3_log.txt` — журналы команд; `reproducibility.md` — точные команды.

**Разделение входов адаптеров.** В Gen3 обе ветви стартуют от одного и того же `results/adaptive/adapters/gen2_random.safetensors`, но учатся на **разных** SFT-каталогах: `results/gen3/sft/control` (обычные закрытия) и `results/gen3/sft/contrast` (перенесённая метка). Смешивания нет; тестовые 40 строк в обучения не входят. В adaptive-генерации `targeted` и `random` тоже имеют равный размер и берутся из одного пула, но `random` выбирается из дополнения к уже отобранным `targeted`-кандидатам — это не независимая равномерная выборка из всего пула.

## 6. Жадная вставка, кратчайшие пути и выполнимость против оптимальности

[`../src/routing.py`](../src/routing.py) — stdlib-only, без OR-Tools. Граф неориентированный; параллельные рёбра схлопываются до минимального времени; `closed_edges` удаляются; `Graph.shortest` — Dijkstra с кэшем по стартовой вершине. `effective_orders` применяет `deadline_updates` к заказам и сообщает о неизвестных ID.

Планировщик обрабатывает заказы в порядке `(deadline, earliest, id)`. Для каждого заказа перебираются все `(vehicle, position)`; сохраняется выполнимая вставка с минимальным суммарным временем, tie-break по `(vehicle_id, position)`. Выполнимость = все плечи связны и все начала обслуживания попадают в окна; ожидание до `earliest` разрешено. Если ни одной выполнимой вставки нет, заказ уходит в `unserved` с причиной, а статус плана — `infeasible`. Оценка `evaluate_plan` заново считает плечи на **truth**-графе и заново проверяет окна с truth-сроками, печатая `disconnected_legs`, `missed_windows`, `unreached_orders`, `unserved_orders` и `coverage`. Ни один заказ не теряется молча.

Важная честность: это детерминированная жадная cheapest-insertion эвристика, **выполнимая конструкция, а не доказанный оптимум**. Слово «optimal» намеренно не используется; OR-Tools, OSRM и др. не применяются. Теоретическая иллюстрация: на том же графе другой порядок вставки мог бы дать меньше пробега — мы это не проверяем и не обещаем.

## 7. Стресс и адаптивный отбор: две оси и комплементарное сравнение

Стресс-набор ([`../src/stress_stage.py`](../src/stress_stage.py)) построен на свежих seed/district (`20261128`, индексы 60+). Окна сжимаются до `[earliest, earliest + s]`, `s ∈ [60,180]`. Оставляем район только если (1) базовый план выполним, (2) тот же план под реальным изменением пропускает ≥1 заказ, (3) gold-переплан при том же truth выполним и обслуживает всех. Это **смещённая выборка**: её отбирают потому, что эффект есть; исходный демо-набор имеет 0/36 опозданий, и частоты со стресса на него не переносятся.

Адаптивный генератор ([`../src/adaptive_stage.py`](../src/adaptive_stage.py)) для каждого ребра кандидата записывает **две независимые оси**:

1. **Визуальная сложность** — пять измеряемых признаков: длина ребра в пикселях, сила красного сигнала выше легенды, число соседних минутных подписей в радиусе 60 px, суммарная степень концов, близость к легенде. Веса `0.28/0.27/0.18/0.15/0.12`; `visual_score` — взвешенная сумма минимакс-нормированных величин.
2. **Практический эффект** — пропущенные заказы + разорванные плечи под truth, выполнимость gold-переплана, дельта времени; `effect_score = 0.7·missed_norm + 0.3·gold`.

По медианам пула строится 2×2: `both_high`, `visual_only`, `effect_only`, `both_low`; `overlap = both_high`, `tradeoff = visual_only + effect_only` (комплементарное сравнение осей). Это описание выборки, не доказательство. Оговорка из [`../results/adaptive/generator-report.md`](../results/adaptive/generator-report.md): `nearby_minute_labels_60px` равен нулю во всех отобранных группах, реально варьируют четыре признака; сумма величин разных единиц физического смысла не имеет.

Сравнение `targeted` против `random`: равное число групп (12/12 train, 3/3 dev) из одного пула; `random` берётся из дополнения к уже выбранным targeted-кандидатам. `final` — независимый розыгрыш из отдельного пула с `--seed2 9127`, без использования оценок сложности; до решения ведущего он был запечатан ([`../results/adaptive/FINAL_DECISION_RECORD.md`](../results/adaptive/FINAL_DECISION_RECORD.md)).

## 8. Gen3: перенесённая метка, две ветви и что реально получилось

[`../src/contrast_stage.py`](../src/contrast_stage.py) строит `contrast-g3-t-*` (train) и `contrast-g3-e-*` (test) с разными seed (`424242` / `424243`). Пары ищутся ограниченным поиском по `routing.py`: соседние рёбра с общим концом, у одного закрытие почти ничего не меняет, у второго ≥1 пропущенное окно и выполнимый gold-переплан. Квоты — цели, а не фильтры: незаполненные квоты добираются обычными парами и честно считаются.

Что записано в [`../data/contrast_gen3/generation_report.json`](../data/contrast_gen3/generation_report.json):

- две обучающие ветви по **45 строк каждая**: `train_contrast` (12 base + 12 road + 9 road_shift + 12 deadline) и `train_control` (12 base + 21 road + 12 deadline);
- **36 общих строк** (`matched_nonroad_rows.matched = 36`, расхождений 0 байт) — это одинаковые `base`/`deadline` и часть `road` на одних и тех же 12 районов;
- **24 нерегулярные строки** в каждой ветви (`layout_counts.irregular = 24`) при 21 регулярной;
- 21 позитивное закрытие в каждой ветви; 9 дополнительных непарных control-районов; тест — 40 строк, 10 групп, seed/ID/сцены непересекаются с обучением.

Обе ветви продолжают `gen2_random` через `--resume-adapter-file` (веса грузятся, **оптимизатор создаётся заново**, без сохранённого состояния), 30 итераций, rank 8, alpha 16, batch 1, lr 1e-4, seed 11. Команды — в [`../results/gen3/PREP_PLAN.md`](../results/gen3/PREP_PLAN.md) и [`../results/gen3/run_gen3.py`](../results/gen3/run_gen3.py).

**Статус результатов.** По состоянию на файлы, которые я проверил (`gen3_log.txt`, `synthetic_comparison.md`, `osm_comparison.md`, `*_{synthetic,osm}_score.json`), прогон **завершён**: все этапы имеют `exit=0`, логи датированы 2026-11-28T08:29…08:59Z. Числа (40 synthetic test-строк; primary `both_positive_roads_exact`):

- `gen2_random`: valid 40/40, joint_exact 34/40, road 5/10, road_shift 9/10, `both_positive_roads_exact 4/10`, pair(base,road) 5/10.
- `gen3_control`: valid 31/40 (9 `schema_error`), joint_exact 30/40, road 4/10, road_shift 6/10, `both_positive_roads_exact 4/10`.
- `gen3_contrast`: valid 38/40 (2 `parse_error`), joint_exact **0/40**, `both_positive_roads_exact 0/10` — честный отрицательный результат, адаптер не помог.

На независимом OSM (24 строки, 8 городов, модели заморожены, OSM не участвовал в обучении или выборе): `gen1` joint 19/24, road pair 3/8; `gen2_targeted` 18/24, 2/8; `gen2_random` 22/24, 6/8; `gen3_control` 19/24, 5/8; `gen3_contrast` 0/24, 0/8. Train-loss в отчётах — качество подгонки под обучающие строки, не тест. Invalid/truncated ответы не чинятся и не считаются правильными. Первичные источники чисел — [`../results/gen3/gen3_log.txt`](../results/gen3/gen3_log.txt), [`../results/gen3/synthetic_comparison.md`](../results/gen3/synthetic_comparison.md) и [`../results/gen3/osm_comparison.md`](../results/gen3/osm_comparison.md).

**Гипотезы ревью против наблюдаемого факта.** Предположения о читаемости плашек с ID и о том, что дообучение должно научить различать соседние ребра, остаются гипотезами: в отчётах они не проверены как причина успеха или неудачи. Наблюдаемый факт — `gen3_contrast` дал `joint_exact 0/40` и `both_positive_roads_exact 0/10` на synthetic и 0/24 на независимом OSM. Файлы не устанавливают причинную связь между оформлением карты, настройками оптимизации и этим результатом.

**Замороженный повтор против нового OSM.** В adaptive-этапе три адаптера (Gen1, Gen2 targeted, Gen2 random) оценивали одинаково на 30 слепых синтетических строках и отдельно **повторно** на старых 12 OSM-строках ([`../results/adaptive/FINAL_SUMMARY.md`](../results/adaptive/FINAL_SUMMARY.md)): synth joint 25/30, 26/30, 28/30; OSM joint 8/12, 8/12, 9/12, road pair 0/4, 0/4, 1/4. В Gen3 отдельно используется **новый** независимый OSM из восьми других городов — это не повтор старых четырёх area, а отдельный held-out с `--split test`, причём все модели уже заморожены.

## 9. Как именно учится локальная модель

Модель — `mlx-community/Qwen3-VL-2B-Instruct-4bit`, кэшированные 4-bit веса, офлайн-флаги `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. «4-bit» означает, что веса **замороженной предобученной** модели квантованы до 4 бит: база не пересчитывается, меняется только маленький адаптер. Это и есть QLoRA в локальном смысле: 4-bit base + LoRA.

**Images и tokens.** Карта превращается в набор визуальных токенов (в логах Gen3: `total_vision_tokens = 67,200` на 30 шагов), текст инструкции — в обычные токены. `apply_chat_template(processor, config, instruction, num_images=1)` собирает диалог; ответ модели — последовательность токенов, которые она предсказывает один за другим.

**SFT и teacher forcing.** Supervised fine-tuning: на входе сообщение пользователя (instruction) и эталонный assistant-ответ — компактный JSON из `target`. При обучении модель видит правильный префикс ответа и предсказывает следующий токен — это teacher forcing. Функция потерь — перекрёстная энтропия (cross entropy) по распределению следующего токена. Флаг `--train-on-completions` означает, что потеря считается **только по токенам завершения (assistant-ответа)**, а не по токенам промпта: модель учится выдавать нужный JSON, а не пересказывать инструкцию.

**LoRA.** Идея: замороженная матрица весов `W` не меняется, а к ней добавляется низкоранговая поправка `ΔW = (alpha / r) · B·A`, где `A` и `B` — две тонкие матрицы ранга `r` (здесь `r = 8`, `alpha = 16`), а `(alpha/r)` — масштаб. Обучаются только `A` и `B`, поэтому адаптер — около 35 МБ, а не полные веса модели. Я намеренно **не называю конкретные слои**, в которые mlx-vlm включает LoRA: в скриптах проекта целевые модули не зафиксированы, используется поведение mlx-vlm по умолчанию. Проверять это нужно в исходниках самой библиотеки, а не догадываться.

**Продолжение лучшего адаптера.** Когда лучший адаптер выбран (в Gen2 — `gen2_random` по dev-парам 6/6), обе ветви Gen3 продолжают именно его. `--resume-adapter-file` загружает веса адаптера, но оптимизатор стартует заново — без накопленных моментов. Это важно: сравнения согласованы по весам, различаются только обучающие строки.

**Батчи, ранг, скорость, шаги.** Реальные настройки из команд: `--batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --max-seq-length 4096 --max-minutes 12 --max-memory-gb 20 --seed 11`. Это **шаги оптимизатора (updates/iterations), не эпохи**: 30 шагов в Gen2/Gen3, **50 шагов** в V2 (`results/labelled_benchmark`), **20 шагов** в пилоте QLoRA. 30 обновлений — не проход по всем 45 строкам обучающей ветви: в логах зафиксировано `total_sequences = 30`, но какие именно последовательности попали в каждый шаг, без журнала выборки не установлено. Поэтому нельзя утверждать, что модель видела все 45 примеров или какие-то конкретные из них; можно говорить только о 30 обновлениях на указанных SFT-каталогах. В батче одна последовательность; `--steps-per-report 5`, `--steps-per-eval 1000`, `--steps-per-save 30` (или 50). Максимум 36/60/25 итераций — это страховка (`--max-iters`), а не целевое число. В логах Gen3: ~8.2 с/шаг, `total_sequences = 30`, `average_sequence_length ≈ 2550`, пик памяти ~19.65 GB. Loss на 5/10/…/30 шагах записан в `progress.jsonl` — это диагностика обучения, не качество на тесте.

**Файлы и логи.** Экспорт: `src/evaluate.py export-sft --gold ... --out-dir results/gen3/sft/... --split train`. Обучение: `python -m mlx_vlm.train ... --adapter-file results/gen3/adapters/gen3_control.safetensors`. Инференс: `results/labelled_benchmark/run_v2.py infer --phase ... --gold ... --split test --out ..._raw.jsonl --info ..._infer_info.json --adapter <path|none>`. Оценка: `src/evaluate.py score --gold ... --pred ..._raw.jsonl --out ..._score.json --details-out ..._details.jsonl`. Всё это дословно воспроизведено в [`../results/gen3/gen3_log.txt`](../results/gen3/gen3_log.txt) и reproducibility-файлах.

**Decode, parser, pair metric.** Генерация: `mlx_generate(..., max_tokens=256, temperature=0.0, verbose=False)` — жадное декодирование, один и тот же промпт до и после обучения; меняется только `adapter_path`. Парсер в `evaluate.py` принимает объект, fences ```json и строку с вкраплённым JSON (`_first_json_object`), нормализует `closed_edges` и `deadline_updates` и помечает `status`: `ok`, `parse_error`, `schema_error`, `missing`. Метрики: `edges_multiset` (порядок не важен), `deadlines_exact`, `joint_exact = оба`; `joint_strict` требует ещё и порядок рёбер. Главная метрика — **pair success**: на одном `pair_id` верны оба варианта (`base` + `road` или `base` + `deadline`). Маржинальные доли и mean delta — только диагностика: в selftest есть случай, где они совпадают, а pair success различается.

**Почему полный граф — опция будущего и без утечки.** Сейчас в модель идут только `image` + `instruction`; `scenario` спрятан и используется только routing.py как эталон. Дать модели полный граф текстом можно было бы как отдельный ablation, но в подготовке Gen3 это прямо помечено как «не часть плана; только если отдельно попросят после оценки» ([`../results/gen3/PREP_PLAN.md`](../results/gen3/PREP_PLAN.md)). Важно: если граф когда-либо подать в промпт, это должно быть **независимым дополнительным сравнением** с теми же замороженными весами — иначе смешаются входы и нельзя будет сказать, что улучшение вызвано именно обучением.

**Ограничения модели.** Точность ID на реальных OSM-картах остаётся низкой: на старом OSM-bench все адаптеры имели road pair 0/4, 0/4, 1/4; на Gen3 synthetic у `gen3_contrast` joint_exact 0/40. Замороженная база часто обрезала вывод (в V1 4/6 parse_error); после дообучения валидность JSON становится 100%, но это не означает понимания карты. Выборки малы (10–12 пар), нет доверительных интервалов, один seed; стресс и final отфильтрованы по признаку опоздания. Время в OSM оценочное, без трафика. Маршрутизатор не доказывает оптимум. Никаких заявлений о внедрении у перевозчика нет.

## 10. Команды из реальных скриптов

Read-only проверки (ничего не пишут):

```
cd "."
PYTHONDONTWRITEBYTECODE=1 python3 src/evaluate.py selftest
PYTHONDONTWRITEBYTECODE=1 python3 src/evaluate.py status
PYTHONDONTWRITEBYTECODE=1 python3 src/osm_stage.py --selftest
PYTHONDONTWRITEBYTECODE=1 python3 src/generate.py --out data/demo --validate-only --quiet
PYTHONDONTWRITEBYTECODE=1 python3 src/routing.py data/demo/dataset.jsonl --json
```

Генерация (пишет в `--out`; задавайте свежий каталог, чтобы не затирать готовое):

```
python3 src/generate.py --out data/labelled_rebuild --districts 36 --seed 7 --label-edge-ids --label-canvas-scale 1.5
python3 src/osm_stage.py --out data/osm_rebuild --areas data/osm_demo/raw/moscow-district.osm --seed 7 --include-service --max-nodes 60 --crop-radius-m 220 --split test --synthetic-train-ref data/labelled_demo/dataset.jsonl
python3 src/stress_stage.py --out data/stress_rebuild
python3 src/adaptive_stage.py --profile gen2 --seed 7331 --seed2 9127
python3 src/contrast_stage.py --out-root data/contrast_gen3 --seed 424242 --test-seed 424243
```

MLX train (из venv Python 3.14.7; та же форма в reproducibility-файлах):

```
VENV=python3
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$VENV" src/evaluate.py export-sft \
  --gold data/contrast_gen3/train_contrast/dataset.jsonl \
  --out-dir results/gen3/sft/contrast --split train \
  --image-root data/contrast_gen3/train_contrast
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$VENV" -m mlx_vlm.train \
  --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit \
  --data results/gen3/sft/contrast --train-split train --train-on-completions \
  --batch-size 1 --gradient-accumulation-steps 1 --iters 30 --learning-rate 1e-4 \
  --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --max-seq-length 4096 \
  --max-minutes 12 --max-memory-gb 20 --seed 11 \
  --resume-adapter-file results/adaptive/adapters/gen2_random.safetensors \
  --adapter-file results/gen3/adapters/gen3_contrast.safetensors
```

Инференс/оценка и маршрутизация (новый `--out`!):

```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$VENV" results/labelled_benchmark/run_v2.py infer \
  --phase local_check --gold data/contrast_gen3/test/dataset.jsonl --split test \
  --out results/gen3/local_raw.jsonl --info results/gen3/local_infer_info.json \
  --adapter results/gen3/adapters/gen3_contrast.safetensors
python3 src/evaluate.py score --gold data/contrast_gen3/test/dataset.jsonl \
  --pred results/gen3/local_raw.jsonl --split test \
  --out results/gen3/local_score.json --details-out results/gen3/local_details.jsonl
python3 src/routing.py data/contrast_gen3/test/dataset.jsonl --json
```

Системный `python3` (3.9.6) не запустит MLX-inference — для этого нужен локальный venv. Перезаписывать готовые результаты не надо.

## 11. Откуда факты

- Код: [`../src/generate.py`](../src/generate.py), [`../src/irregular_graph.py`](../src/irregular_graph.py), [`../src/osm_stage.py`](../src/osm_stage.py), [`../src/routing.py`](../src/routing.py), [`../src/stress_stage.py`](../src/stress_stage.py), [`../src/adaptive_stage.py`](../src/adaptive_stage.py), [`../src/contrast_stage.py`](../src/contrast_stage.py), [`../src/evaluate.py`](../src/evaluate.py).
- Воспроизводимость: [`../README.md`](../README.md), [`../results/baseline/reproducibility.md`](../results/baseline/reproducibility.md), [`../results/qlora/reproducibility.md`](../results/qlora/reproducibility.md), [`../results/labelled_benchmark/reproducibility.md`](../results/labelled_benchmark/reproducibility.md), [`../results/gen3/PREP_PLAN.md`](../results/gen3/PREP_PLAN.md), [`../results/gen3/gen3_log.txt`](../results/gen3/gen3_log.txt).
- Результаты: [`../results/labelled_benchmark/summary_counts.json`](../results/labelled_benchmark/summary_counts.json), [`../results/adaptive/FINAL_SUMMARY.md`](../results/adaptive/FINAL_SUMMARY.md), [`../results/adaptive/FINAL_DECISION_RECORD.md`](../results/adaptive/FINAL_DECISION_RECORD.md), [`../results/gen3/synthetic_comparison.md`](../results/gen3/synthetic_comparison.md), [`../results/gen3/osm_comparison.md`](../results/gen3/osm_comparison.md), [`../results/visual_diagnostic/README.md`](../results/visual_diagnostic/README.md).
- Пример и метаданные: [`../data/contrast_gen3/train_contrast/manifest.json`](../data/contrast_gen3/train_contrast/manifest.json), [`../data/contrast_gen3/generation_report.json`](../data/contrast_gen3/generation_report.json), [`../data/osm_independent/PROVENANCE.json`](../data/osm_independent/PROVENANCE.json).

Если где-то я назвал что-то «теоретическим примером» — это иллюстрация, а не измеренный факт. Единичные числа относятся к конкретным небольшим наборам и конкретной модели Qwen3-VL-2B-Instruct-4bit; общих выводов о визуально-языковых моделях они не дают.
