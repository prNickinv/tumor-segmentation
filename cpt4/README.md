# Сегментация опухолей печени на КТ

FastAPI принимает один трёхмерный снимок NIfTI-1 `.nii.gz` и имя одной модели. В ответе приходит JSON со сводкой и ссылкой на бинарную маску. Все запросы и ответы описаны типизированными схемами Pydantic v2 и отображаются в Swagger UI (`/docs`).

Доступные модели перечислены в `GET /models`. Сейчас подключена `light_ml` — двухэтапный пайплайн LightGBM и XGBoost. В каждом запросе `POST /forward` передается поле формы `model`. Для сравнения двух моделей снимок отправляется дважды, каждый раз со своим именем модели.

## Запуск

Нужны Docker Compose и доступ к интернету для первой сборки и скачивания весов. Выполняйте команды из директории `cpt4`. Загрузчик сам получит оба файла [light_ml v1.0.0](https://github.com/prNickinv/tumor-segmentation/releases/tag/light_ml-v1.0.0) из GitHub Releases. Локальная папка с моделями и токен GitHub не требуются.

При первом запуске необходимо создать локальный `.env` из [.env.example](.env.example). Команды ниже заполнят пароли и JWT-секрет случайными значениями и сохранят существующий `.env`, если он уже есть. Этот файл исключён из Git. Его необходимо сохранить для повторных запусков с той же базой данных.

```bash
(
    umask 077
    test -e .env || sed \
        -e "s/^API_PASSWORD=$/API_PASSWORD=$(openssl rand -hex 16)/" \
        -e "s/^JWT_SECRET=$/JWT_SECRET=$(openssl rand -hex 32)/" \
        -e "s/^POSTGRES_PASSWORD=$/POSTGRES_PASSWORD=$(openssl rand -hex 16)/" \
        .env.example > .env
)

docker compose up -d --build
docker compose logs -f api
```

Перед запуском API контейнер автоматически применяет миграции Alembic командой `alembic upgrade head`, создавая схему на пустой базе данных. Повторный запуск сохраняет данные. При необходимости применить миграции вручную или проверить текущую ревизию требуется выполнить:

```bash
docker compose exec api alembic upgrade head
docker compose exec api alembic current
```

При ручном заполнении [.env.example](.env.example) задайте `API_USERNAME`, `API_PASSWORD`, `POSTGRES_PASSWORD` (пароль базы данных PostgreSQL) и `JWT_SECRET` длиной от 32 символов. Порт сервиса настраивается через `API_PORT` (по умолчанию `8000`), а UID непривилегированного пользователя `api`, от имени которого запускается контейнер приложения (`USER api` в [Dockerfile](Dockerfile)), — через `APP_UID` (по умолчанию `1000`).

После сообщения `Application startup complete` выйдите из просмотра логов через Ctrl+C. Откройте [Swagger UI](http://127.0.0.1:8000/docs). Для входа нажмите **Authorize** и укажите `API_USERNAME` и `API_PASSWORD` из `.env`. Токен действует 6 часов. После повторного входа и перезапуска контейнеров история и маски остаются доступны.

Остановить сервис можно командой `docker compose down`. Веса, история и маски сохраняются в отдельных томах Docker. В PostgreSQL записываются ID, время, имя и версия модели, число вокселей, объём и время инференса. В старых записях версия и `inference_ms` будут `null`. Сама маска лежит в томе `masks`. Сервис не сохраняет исходную КТ или её имя в истории. Compose проверяет готовность API запросом `GET /health`.

## Загрузка и обновление весов

При запуске контейнер `model_loader` читает [models.json](models.json). Для каждой модели там указаны версия, тег релиза и SHA-256 каждого файла. Загрузчик проверяет существующие файлы и скачивает только недостающие или повреждённые. Веса `light_ml` находятся в томе `model_weights` в каталоге `/models/light_ml/1.0.0/`. При повторном запуске с исправным кешем загрузчику не нужен доступ к GitHub.

FastAPI запускается после успешного завершения загрузчика и получает том весов только для чтения. Перед загрузкой в память API ещё раз проверяет SHA-256. Если файл недоступен или контрольная сумма не совпала, необходимо проверить `docker compose logs model_loader`. После устранения причины требуется повторить `docker compose up -d --build`.

Для обновления опубликуйте файлы под новым тегом в GitHub Releases. Укажите новую версию, тег и контрольные суммы в `models.json`, затем выполните `docker compose up -d --build`. Для отката верните прежнюю запись и повторите команду. Старые версии остаются в томе.

## Пример с curl

Понадобится `jq`. В примере используется снимок из MSD Task03 Liver. Данный КТ-снимок можно получить по ссылке на [Google Drive](https://drive.google.com/file/d/1nmYNrLm2hiqztG_0X201IAf2DClFEe7_/view?usp=sharing) или [Hugging Face](https://huggingface.co/datasets/nielsRocholl/universal-lesion-segmentation/blob/c0b903df3ed0c0e95d8069838b2335fa16445a7d/MSD/Task03_Liver/imagesTr/liver_0.nii.gz).

```bash
BASE=http://127.0.0.1:8000
SCAN=../../data/raw/msd_task03_liver/Task03_Liver/imagesTr/liver_0.nii.gz
curl -fsS "$BASE/health"
curl -fsS "$BASE/models" | jq

TOKEN=$(curl -fsS "$BASE/token" \
    --data-urlencode "username=$(sed -n 's/^API_USERNAME=//p' .env)" \
    --data-urlencode "password=$(sed -n 's/^API_PASSWORD=//p' .env)" | jq -er .access_token)

RESULT=$(curl -fsS "$BASE/forward" \
    -H "Authorization: Bearer $TOKEN" -F "model=light_ml" -F "file=@$SCAN")
echo "$RESULT" | jq

MASK_URL=$(echo "$RESULT" | jq -er .mask_url)
curl -fsS "$BASE$MASK_URL" -H "Authorization: Bearer $TOKEN" -o mask.nii.gz
curl -fsS "$BASE/history?model=light_ml&limit=10&offset=0" -H "Authorization: Bearer $TOKEN" | jq
curl -fsS "$BASE/stats" | jq
```

Ожидаемый ответ `GET /health`:

```json
{"status": "ok"}
```

Ожидаемый ответ `GET /stats` после одного успешного `POST /forward` (считается из истории в БД, после перезапуска значения сохраняются):

```json
{"calls": 1, "p50_ms": 812.5, "p95_ms": 812.5}
```

Ожидаемый ответ `POST /forward` (код `201`):

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "created_at": "2026-12-24T10:15:30.123456Z",
  "model": "light_ml",
  "model_version": "1.0.0",
  "tumor_voxels": 1482,
  "volume_cm3": 2.964,
  "inference_ms": 812.5,
  "mask_url": "/history/550e8400-e29b-41d4-a716-446655440000/mask"
}
```

Ожидаемый ответ `GET /history` (код `200`):

```json
{
  "total": 1,
  "limit": 10,
  "offset": 0,
  "items": [
    {
      "id": "550e8400-e29b-41d4-a716-446655440000",
      "created_at": "2026-12-24T10:15:30.123456Z",
      "model": "light_ml",
      "model_version": "1.0.0",
      "tumor_voxels": 1482,
      "volume_cm3": 2.964,
      "inference_ms": 812.5,
      "mask_url": "/history/550e8400-e29b-41d4-a716-446655440000/mask"
    }
  ]
}
```

Удаление записи по ID или полная очистка истории (код `204` без тела ответа):

```bash
ID=$(echo "$RESULT" | jq -er .id)
curl -fsS -X DELETE "$BASE/history/$ID" -H "Authorization: Bearer $TOKEN"
# или полная очистка истории:
curl -fsS -X DELETE "$BASE/history" -H "Authorization: Bearer $TOKEN"
```

## Маршруты

| Метод и путь | Доступ | Результат |
| --- | --- | --- |
| `GET /info` | Открытый | Описание сервиса, подключённых моделей и форматов |
| `GET /models` | Открытый | Имена, версии и описания подключённых моделей |
| `GET /health` | Открытый | Готовность после загрузки моделей и проверки соединения с БД |
| `GET /stats` | Открытый | Число успешных предсказаний в истории и квантили времени инференса (`p50_ms`, `p95_ms`) |
| `POST /token` | Логин и пароль | JWT по полям формы `username` и `password` |
| `POST /forward` | JWT | Принимает `multipart/form-data` с обязательными полями `file` и `model`. Возвращает `201` и сводку |
| `GET /history` | JWT | Страница истории команды от новых записей к старым |
| `GET /history/{id}/mask` | JWT | Скачивание маски `.nii.gz` |
| `DELETE /history/{id}` | JWT | Удаление одной записи и её маски |
| `DELETE /history` | JWT | Полная очистка истории команды и всех связанных масок |

В сводке `model` и `model_version` указывают, какая модель выполнила расчёт. Поле `tumor_voxels` содержит количество единиц в маске, `volume_cm3` — их суммарный объём на сетке исходной КТ, `inference_ms` — время чтения снимка и расчёта модели в миллисекундах. Поле `mask_url` содержит относительный путь. Для скачивания нужен тот же заголовок авторизации.

Неизвестная модель, фильтры при `DELETE /history` или нечитаемый снимок дают `400`, ошибка входа или отсутствующий/неверный/просроченный токен — `401`, неизвестная запись или маска — `404`, отсутствие обязательного поля или некорректные параметры запроса — `422`. На входе допускается до 300 млн вокселей. Если единицы длины в заголовке не указаны, сервис считает их миллиметрами.

## История и удаление

`GET /history` возвращает объект с массивом `items`, общим количеством отфильтрованных записей `total` до пагинации и значениями `limit` и `offset`. Сначала применяются фильтры, затем устойчивая сортировка от новых записей к старым (`created_at DESC, id DESC`), после чего выбирается нужная страница. Если совпадений нет, возвращается пустой список `items`. Все параметры запроса необязательны.

| Параметр | Назначение |
| --- | --- |
| `model`, `model_version` | Точное совпадение имени и версии. Каждый фильтр можно использовать отдельно |
| `date_from`, `date_to` | Границы периода включительно. Принимаются даты и отметки времени ISO 8601. По умолчанию используется UTC |
| `limit` | Размер страницы от 1 до 100, по умолчанию 20 (при `<= 0` возвращается `422`) |
| `offset` | Число пропускаемых записей, по умолчанию 0 (при `< 0` возвращается `422`) |

Например, `GET /history?model=light_ml&model_version=1.0.0&date_from=2026-12-01&date_to=2026-12-31&limit=10&offset=10` вернёт вторую страницу за декабрь, включая весь последний день.

Оба маршрута удаления возвращают `204` без тела ответа. Для отсутствующего ID вернётся `404`. **Удаление затрагивает общую историю команды.** Для одной записи используйте `DELETE /history/{id}`. Полная очистка через `DELETE /history` не принимает параметры запроса и при их передаче возвращает `400`. Изменения сохраняются в PostgreSQL и на диске даже после перезапуска приложения. Веса моделей сохраняются.

## Архитектура и зависимости

Код сервиса разделён на независимые модули в каталоге `app/`:

- [main.py](app/main.py) — маршруты FastAPI, преобразование доменных ошибок в HTTP-коды;
- [auth.py](app/auth.py) — выдача JWT (`POST /token`) и зависимость проверки токена `require_token`;
- [schemas.py](app/schemas.py) — типизированные схемы запросов, ответов и фильтров на Pydantic v2;
- [service.py](app/service.py) — инференс, фильтрации истории и атомарного удаления файлов и записей;
- [database.py](app/database.py) — ORM-модель `Prediction` (SQLAlchemy) и генератор сессии `get_session`;
- [scan.py](app/scan.py) и `app/ml/` — валидация NIfTI-1, загрузка/проверка весов и ML-пайплайн сегментации.

Связь модулей и зависимостей (`Depends`) на примере запроса `POST /forward`:

1. Защищённый роутер через `Depends(require_token)` проверяет подпись `HS256`, наличие `sub` и срок действия `exp` токена из заголовка `Authorization: Bearer <token>` (при ошибке возвращает `401`).
2. FastAPI валидирует обязательные поля формы `file` и `model` (при их отсутствии возвращает `422`) и передаёт в обработчик `forward()` сессию SQLAlchemy через `Depends(get_session)`.
3. Обработчик проверяет расширение `.nii.gz` и наличие модели в реестре (`400` при ошибке), затем передаёт поток файла, имя модели и сессию БД в `PredictionService.predict()`.
4. `PredictionService` под блокировкой (`threading.Lock`) валидирует КТ через `read_scan()`, запускает `segmenter.predict()`, сохраняет бинарную маску `.nii.gz` в `/masks` и фиксирует новую запись `Prediction` в PostgreSQL через SQLAlchemy ORM.
5. Возвращённый ORM-объект преобразуется в Pydantic-схему `PredictionSummary` с вычисляемым полем `mask_url` и отправляется клиенту с кодом `201`.

## Как работает light_ml

После пересчёта на шаг 2 мм допустимо до 64 млн вокселей и хотя бы четыре вокселя по каждой оси.

1. Сервис приводит оси к RAS и пересчитывает КТ сначала на шаг 2 мм, затем на 4 мм. На крупной сетке усредняет вероятности пяти моделей LightGBM и выделяет область печени.
2. Внутри этой области на сетке 2 мм алгоритм SLIC выделяет супервоксели. Для каждого сервис вычисляет 50 признаков, включая статистики HU, положение и контраст с соседями.
3. Пять моделей XGBoost дают среднюю вероятность опухоли. Пороги и минимальный размер связной компоненты берутся из файлов моделей.
4. Сервис возвращает маску в исходные размеры и ориентацию КТ. Значение 1 обозначает выделенную область опухоли, 0 — фон.

Расчёт на CPU выполняется синхронно, по одному снимку за раз. Исходные ноутбуки лежат в [cpt3](../cpt3/classical-ml-baseline/).

## Как подключить модель

1. Создайте модуль в `app/ml/` по примеру [light_ml](app/ml/light_ml/pipeline.py). Класс принимает путь к каталогу весов, содержит строку `description` и метод `predict(image)`. На входе и выходе метода — `nibabel.Nifti1Image`. Маска должна быть бинарной и совпадать с исходной КТ по размерам и ориентации.
2. Импортируйте класс в [registry.py](app/ml/registry.py) и добавьте в `MODELS` пару из уникального имени и класса. Это имя используется в API и истории.
3. Опубликуйте веса в GitHub Releases и добавьте в `models.json` запись под тем же именем, что и в `MODELS`. Для расчёта SHA-256 на macOS используйте `shasum -a 256 имя_файла`.
4. Пересоберите сервис через `docker compose up -d --build`. Все зарегистрированные модели загружаются один раз при старте и появляются в `/models` и Swagger UI.

## Разработка и проверки

У сервиса собственные [pyproject.toml](pyproject.toml) и [poetry.lock](poetry.lock) для Python 3.12 и Poetry 2.5.1. Рабочий образ содержит только основные зависимости. В группу `dev` входят Ruff, mypy, pytest и HTTP-клиент для TestClient.

Автоматические тесты ([tests/test_api.py](tests/test_api.py) и [tests/test_downloader.py](tests/test_downloader.py)) на `pytest` и `TestClient` используют отдельные тестовые данные, временную SQLite с миграциями Alembic и подмену моделей, поэтому скачивать веса не требуется. Тесты проверяют `GET /info` и `GET /models`, защиту JWT (`401`), ошибки валидации (`422` и `400`), основной сценарий `POST /forward` со скачиванием маски, фильтрацию и пагинацию `GET /history`, удаление записей (`DELETE /history`), `GET /stats`, а также кеширование и проверку SHA-256 загрузчиком.

Для проверки без установки Python и Poetry выполните из `cpt4` следующие команды:

```bash
docker build --target development -t cpt4-dev .
docker run --rm --network none -v "$PWD:/src:ro" -w /src \
    -e MYPY_CACHE_DIR=/tmp/mypy -e RUFF_NO_CACHE=true cpt4-dev \
    sh -c 'poetry check --lock --strict && ruff check . && ruff format --check . && mypy . && pytest -q -p no:cacheprovider'
```

Для отдельной локальной разработки с Poetry откройте `cpt4` в терминале без активного окружения другого проекта. Используйте установленный Poetry 2.5.1, который читает конфигурацию текущей папки:

```bash
poetry install --no-root
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy .
poetry run pytest -q
```
