# Внешние компоненты и атрибуция

## OpenStreetMap

Геометрия дорожной сети получена из OpenStreetMap.

**© OpenStreetMap contributors**

Лицензия: Open Database License (ODbL) 1.0
https://www.openstreetmap.org/copyright

Для каждой использованной выгрузки в `data/osm_*/PROVENANCE.json` сохранены URL, границы области, дата получения и SHA-256. Атрибуция также находится в `data/osm_*/ATTRIBUTION.txt`.

Заказы, курьеры, окна доставки и события перекрытий созданы генератором и не являются данными OpenStreetMap.

## Qwen3-VL

В опытах использована модель `mlx-community/Qwen3-VL-2B-Instruct-4bit`.

- Техническое описание: https://arxiv.org/abs/2511.21631
- Модель: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
- 4-битная версия для MLX: https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit

Веса модели и обученные адаптеры не включены в репозиторий.

## Программные инструменты

- Python — https://www.python.org/
- Pillow — https://python-pillow.org/
- NumPy — https://numpy.org/
- MLX — https://github.com/ml-explore/mlx
- MLX-VLM — https://github.com/Neywa-Labs/mlx-vlm

Лицензии перечисленных пакетов применяются к самим пакетам. Лицензия авторского кода и синтетических данных этого проекта отдельно не заявлена.
