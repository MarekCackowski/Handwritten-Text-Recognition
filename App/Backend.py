import asyncio
import os
import io
import json
import re
import uuid
import tempfile
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
import magic

import cv2 as cv
import numpy as np
import Levenshtein

import uvicorn
import redis.asyncio as redis_async
from celery import Celery

from prometheus_fastapi_instrumentator import Instrumentator

# Framework API i Chmura
from fastapi import FastAPI, Header, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from minio import Minio
from fpdf import FPDF
from starlette.websockets import WebSocket, WebSocketDisconnect

# Obsługa wyjątków i logi
import json
from json import JSONDecodeError
from minio.error import S3Error
from pymongo.errors import PyMongoError
from redis.exceptions import RedisError
from fastapi import HTTPException
import logging
from passlib.context import CryptContext

# Logi
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Konfiguracja szyfrowania haseł
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Konfiguracja
MONGO_URL = os.getenv("MONGO_URL", "mongodb://mongodb:27017")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
MINIO_URL = os.getenv("MINIO_URL", "minio:9000")
HTR_DATA_DIR = os.getenv("HTR_DATA_DIR", os.path.join(os.getenv("BASE_DIR", "/app/Data"), "user_data"))

# Klienci
redis_client = redis_async.Redis(host=REDIS_HOST, port=6379, db=0, decode_responses=True)
minio_client = Minio(MINIO_URL, access_key="admin", secret_key="admin123", secure=False)

celery_app = Celery("htr_tasks", broker=f"redis://{REDIS_HOST}:6379/0", backend=f"redis://{REDIS_HOST}:6379/1")

if not minio_client.bucket_exists("htr-bucket"):
    minio_client.make_bucket("htr-bucket")

MAX_FILE_SIZE = 5 * 1024 * 1024 # Limit 5 MB na obraz
ALLOWED_MIME_TYPES = {'image/jpeg', 'image/png', 'image/webp'}

def validate_uploaded_image(file_stream):
    """ Weryfikuje nagłówki MIME oraz rozmiar pliku chroniąc vRAM i RAM serwera. """
    file_stream.seek(0, 2) 
    file_size = file_stream.tell()
    file_stream.seek(0) 
    
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Plik jest zbyt duży. Maksymalny rozmiar to 5 MB.")
        
    file_header = file_stream.read(2048)
    file_stream.seek(0) 
    
    mime_type = magic.from_buffer(file_header, mime=True)
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail=f"Niedozwolony format pliku ({mime_type}). Dozwolone to: JPG, PNG, WEBP.")
        
    return True

# Globalny stan API (Tylko baza)
state: Dict[str, Any] = {
    "db_client": None,
    "db": None
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Zwalnia zasoby API po zakończeniu działania. """
    # API łączy się z bazą asynchronicznie
    state["db_client"] = AsyncIOMotorClient(MONGO_URL)
    state["db"] = state["db_client"]["htr_database"]
    yield
    if state["db_client"]: state["db_client"].close()


app = FastAPI(lifespan=lifespan, title="Bilingual HTR API (Lightweight Gateway)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

instrumentator = Instrumentator().instrument(app)
instrumentator.expose(app)


@app.post("/token")
async def login(username: str = Form(...), password: str = Form(...)):
    """ Logowanie w oparciu o MongoDB. """
    try:
        user = await state["db"].users.find_one({"username": username})
    except Exception as e:
        logger.error(f"Błąd bazy danych podczas logowania: {e}")
        raise HTTPException(status_code=500, detail="Błąd wewnętrzny serwera")

    if not user:
        raise HTTPException(status_code=401, detail="Nieprawidłowy login lub hasło")

    if not pwd_context.verify(password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Nieprawidłowy login lub hasło")

    return {
        "access_token": str(user["username"]),
        "token_type": "bearer",
        "role": user.get("role", "user")
    }

def sanitize_identifier(raw_id: Optional[str], fallback: str = "default_user") -> str:
    """ Oczyszcza identyfikator użytkownika lub nazwę pliku przed użyciem w ścieżkach i kluczach. """
    cleaned = os.path.basename(str(raw_id or "").strip())
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", cleaned).strip("._-")
    return cleaned or fallback


def resolve_user_id(form_user_id: str, authorization: Optional[str]) -> str:
    """ Pobiera i sanityzuje identyfikator użytkownika z nagłówka Bearer (priorytet) lub formularza. """
    if authorization and authorization.lower().startswith("bearer "):
        token_user = authorization.split(" ", 1)[1].strip()
        if token_user:
            return sanitize_identifier(token_user)
    if form_user_id:
        return sanitize_identifier(form_user_id)
    return "default_user"


@app.post("/process-document")
async def process_document(
    file: UploadFile = File(...),
    user_id: str = Form("default_user"),
    language: str = Form("pl"),
    authorization: Optional[str] = Header(default=None),
):
    """ Przetwarza dokument i zwraca identyfikator zadania. Wzbogacone o twardą walidację i asynchroniczne I/O. """
    # Najpierw sprawdzenie nagłówków i rozmiaru pliku w puli wątków, aby nie blokować EventLoop
    await asyncio.to_thread(validate_uploaded_image, file.file)
    resolved_user_id = resolve_user_id(user_id, authorization)

    # Generowanie unikalnego identyfikatora zadania i bezpiecznej nazwy obiektu w MinIO
    task_id = str(uuid.uuid4())
    safe_filename = sanitize_identifier(file.filename, fallback="document.png")
    object_name = f"raw_scans/{task_id}_{safe_filename}"

    # Czytanie pliku i zapis do MinIO bez blokowania EventLoop
    fb = await file.read()
    await asyncio.to_thread(
        minio_client.put_object,
        "htr-bucket", object_name, io.BytesIO(fb), len(fb)
    )

    # Zapisanie statusu zadania w Redis (z TTL) i wysłanie do Celery w wątku
    await redis_client.set(f"task:{task_id}:status", "PROCESSING", ex=86400)
    await asyncio.to_thread(
        celery_app.send_task,
        "worker.process_document",
        args=[task_id, object_name, resolved_user_id, language]
    )
    return {"task_id": task_id}


@app.get("/status/{task_id}")
async def get_task_status(task_id: str):
    """ Zwraca status zadania. """
    status = await redis_client.get(f"task:{task_id}:status")
    if status == "SUCCESS":
        res = await redis_client.get(f"task:{task_id}:result")
        return {"status": status, "result": json.loads(res)}
    return {"status": status or "NOT_FOUND"}


@app.post("/submit-feedback")
async def submit_feedback(
    document_id: str = Form(...),
    word_id: str = Form(...),
    box: str = Form(...),
    correct_text: str = Form(...),
    user_id: str = Form("default_user"),
    authorization: Optional[str] = Header(default=None),
):
    resolved_user_id = resolve_user_id(user_id, authorization)
    try:
        bx, by, bw, bh = [int(round(float(v))) for v in json.loads(box)]

        response = await asyncio.to_thread(minio_client.get_object, "htr-bucket", document_id)
        try:
            img_data = await asyncio.to_thread(response.read)
        finally:
            response.close()
            response.release_conn()

        img_array = np.frombuffer(img_data, np.uint8)

        def process_and_save_crop():
            full_img = cv.imdecode(img_array, cv.IMREAD_GRAYSCALE)
            if full_img is None:
                raise ValueError("Błąd dekodowania wejściowego obrazu.")

            h_img, w_img = full_img.shape[:2]
            x1 = max(0, min(bx, w_img))
            y1 = max(0, min(by, h_img))
            x2 = max(x1, min(bx + bw, w_img))
            y2 = max(y1, min(by + bh, h_img))
            crop = full_img[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError("Pusty wycinek obrazu dla podanych współrzędnych box.")

            path = os.path.join(HTR_DATA_DIR, resolved_user_id, "retrain_images")
            os.makedirs(path, exist_ok=True)
            fname = f"{resolved_user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            fpath = os.path.join(path, fname)
            cv.imwrite(fpath, crop)
            return fpath

        fpath = await asyncio.to_thread(process_and_save_crop)

        await state["db"].user_corrections.insert_one({
            "user_id": resolved_user_id,
            "document_id": document_id,
            "word_id": word_id,
            "image_path": fpath,
            "ground_truth": correct_text,
            "used_for_training": False,
            "created_at": datetime.now(timezone.utc)
        })
        return {"status": "Feedback zapisany."}

    except ValueError as e:
        logger.error(f"Błąd przetwarzania obrazu: {e}")
        raise HTTPException(status_code=400, detail="Nie udało się zdekodować oryginału dokumentu z chmury.")
    except (JSONDecodeError, TypeError):
        raise HTTPException(status_code=400, detail="Błędny format pola 'box'. Oczekiwano JSON [x,y,w,h].")
    except S3Error as e:
        logger.error(f"Błąd MinIO: {e}")
        raise HTTPException(status_code=502, detail="Błąd pobierania obrazu z magazynu MinIO.")
    except (PyMongoError, RedisError) as e:
        logger.error(f"Błąd bazy/cache: {e}")
        raise HTTPException(status_code=500, detail="Błąd zapisu poprawki w bazie danych.")
    except OSError as e:
        logger.error(f"Błąd systemu plików: {e}")
        raise HTTPException(status_code=507, detail="Błąd zapisu wycinka obrazu na serwerze.")


@app.post("/generate-pdf")
async def generate_pdf(
    payload: Dict[str, Any],
    authorization: Optional[str] = Header(default=None),
):
    """ Generuje raport PDF nakładający tekst (lub poprawki) na oryginał. """
    document_ids = payload.get("document_ids", [])
    user_id = resolve_user_id(str(payload.get("user_id", "default_user")), authorization)

    if not document_ids:
        raise HTTPException(status_code=400, detail="Nie przekazano identyfikatorów dokumentów.")

    # Asynchroniczne zebranie wszystkich potrzebnych danych (Baza + Chmura)
    pages_data = []
    for doc_id in document_ids:
        try:
            page_record = await state["db"].prediction_history.find_one({
                "user_id": user_id,
                "data.document_id": doc_id
            })
            if not page_record:
                logger.info(f"Pominięto {doc_id}: brak rekordu w prediction_history.")
                continue

            corrections_cursor = state["db"].user_corrections.find({
                "user_id": user_id,
                "document_id": doc_id
            })
            corrections_map = {c["word_id"]: c["ground_truth"] async for c in corrections_cursor}

            # Asynchroniczne pobranie z MinIO i gwarantowane zamknięcie połączenia
            response = await asyncio.to_thread(minio_client.get_object, "htr-bucket", doc_id)
            try:
                img_data = await asyncio.to_thread(response.read)
            finally:
                response.close()
                response.release_conn()

            pages_data.append({
                "img_data": img_data,
                "words": page_record["data"].get("words", []),
                "corrections_map": corrections_map
            })
        except S3Error as e:
            logger.error(f"Błąd MinIO przy pobieraniu {doc_id}: {e}")
            continue
        except Exception as e:
            logger.error(f"Błąd przy przygotowywaniu danych dla {doc_id}: {e}")
            continue

    if not pages_data:
        raise HTTPException(status_code=404, detail="Brak kompletnych danych do wygenerowania raportu.")

    def build_and_upload_pdf():
        """ Synchroniczna, ciężka budowa pliku PDF i wysyłka do chmury (izolowana w wątku CPU, żeby uniknąć blokowania EventLoop) """
        pdf = FPDF(unit="pt")

        # Wczytanie czcionki DejaVuSans, jeśli jest dostępna, aby poprawnie renderować polskie znaki
        font_candidates = [
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
        dejavu_path = next((p for p in font_candidates if os.path.exists(p)), None)
        if dejavu_path:
            pdf.add_font("DejaVu", "", dejavu_path)
            pdf.set_font("DejaVu", "", 12)
        else:
            logger.warning("Brak pliku DejaVuSans.ttf. Polskie znaki zostaną znormalizowane w PDF.")
            pdf.set_font("Helvetica", "", 12)

        # Inicjalizacja metryk do raportu
        t_edit_dist, t_chars, t_gain, w_count = 0, 0, 0, 0

        # Renderowanie każdej strony i nakładanie tekstu na oryginał
        for page in pages_data:
            img = cv.imdecode(np.frombuffer(page["img_data"], np.uint8), cv.IMREAD_GRAYSCALE)
            if img is None:
                continue

            h_img, w_img = img.shape
            pdf.add_page(format=(w_img, h_img))

            # Renderowanie oryginalnego obrazu jako tło PDF
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img:
                tmp_img.write(page["img_data"])
                tmp_img_path = tmp_img.name
            # Używamy try/finally, aby upewnić się, że tymczasowy plik zostanie usunięty po użyciu
            try:
                pdf.image(tmp_img_path, x=0, y=0, w=w_img, h=h_img)
            finally:
                if os.path.exists(tmp_img_path):
                    os.remove(tmp_img_path)
            pdf.set_text_color(0, 0, 255)

            # Renderowanie słów i nakładanie poprawek, jeśli istnieją
            for word in page["words"]:
                bx, by, bw, bh = word["box"]
                w_id = word.get("word_id")
                pred_text = word["final_result"]
                gt = page["corrections_map"].get(w_id)

                final_text = gt if gt else pred_text

                if gt:
                    t_edit_dist += Levenshtein.distance(pred_text, gt)
                    t_chars += len(gt)

                # Zapisujemy informacje o pewności i liczbie słów do metryk raportu
                t_gain += word.get("confidence", 0)
                w_count += 1

                # Renderowanie tekstu na PDF, z uwzględnieniem czcionki i rozmiaru
                if final_text.strip():
                    render_text = final_text if dejavu_path else final_text.encode("latin-1", "replace").decode("latin-1")
                    pdf.set_font(pdf.font_family, size=max(6, bh * 0.75))
                    pdf.set_xy(bx, by)
                    pdf.cell(w=bw, h=bh, text=render_text, border=0)

        # Generowanie unikalnej nazwy pliku PDF i zapis do MinIO
        report_id = uuid.uuid4().hex
        pdf_name = f"reports/{user_id}/HTR_Report_{report_id}.pdf"

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_pdf:
            pdf.output(tmp_pdf.name)
            tmp_pdf_path = tmp_pdf.name

        # Wysyłka do MinIO w trybie blokującym, aby uniknąć problemów z asynchronicznym I/O przy dużych plikach
        try:
            minio_client.fput_object("htr-bucket", pdf_name, tmp_pdf_path)
        finally:
            if os.path.exists(tmp_pdf_path):
                os.remove(tmp_pdf_path)

        # Obliczanie metryk raportu
        f_cer = (t_edit_dist / max(1, t_chars)) * 100 if t_chars else 0.0
        a_conf = (t_gain / max(1, w_count)) * 100 if w_count else 0.0

        return pdf_name, f_cer, a_conf

    # Uruchomienie wyizolowanej funkcji w puli wątków
    try:
        pdf_name, final_cer, avg_confidence = await asyncio.to_thread(build_and_upload_pdf)

        # Generowanie linku też wymaga komunikacji HTTP z MinIO, więc przenosimy do wątku
        download_url = await asyncio.to_thread(
            minio_client.presigned_get_object, "htr-bucket", pdf_name, expires=timedelta(hours=1)
        )

        return {
            "status": "success",
            "download_url": download_url,
            "metrics": {
                "cer": round(final_cer, 2),
                "avg_confidence": round(avg_confidence, 2),
                "user_id": user_id
            }
        }
    except S3Error as e:
        logger.error(f"Błąd MinIO podczas generowania raportu PDF: {e}")
        raise HTTPException(status_code=502, detail="Błąd wysyłki raportu PDF do magazynu MinIO.")
    except Exception as e:
        logger.error(f"Błąd zapisu/wysyłki raportu PDF: {e}")
        raise HTTPException(status_code=500, detail="Błąd przetwarzania raportu PDF w infrastrukturze chmurowej.")

@app.post("/trigger-adaptation/{user_id}")
async def trigger_adaptation(
    user_id: str,
    language: str = "pl",
    authorization: Optional[str] = Header(default=None),
):
    """ Zleca uczenie do Workera z atomową blokadą TTL i weryfikacją identyfikatora użytkownika. """
    resolved_user_id = resolve_user_id(user_id, authorization)
    lock_key = f"user:{resolved_user_id}:is_adapting"

    # Czekamy, aż Redis zwróci True, żeby uniemożliwić wielokrotne uruchamianie adaptacji dla tego samego użytkownika w tym samym czasie
    acquired = await redis_client.set(lock_key, "True", nx=True, ex=3600)
    if not acquired:
        return {"status": "busy", "message": "Proces adaptacji już trwa."}

    # Wysyłamy zadanie do Workera w wątku, aby nie blokować EventLoop. W razie błędu zwalniamy blokadę i logujemy problem.
    try:
        await asyncio.to_thread(
            celery_app.send_task,
            "worker.run_adaptation",
            args=[resolved_user_id, language]
        )
    except Exception as e:
        await redis_client.delete(lock_key)
        logger.error(f"Błąd zlecania adaptacji dla {resolved_user_id}: {e}")
        raise HTTPException(status_code=502, detail="Nie udało się zlecić adaptacji w Workerze.")

    return {"status": "started", "task": "adaptation"}


@app.websocket("/ws/status/{task_id}")
async def websocket_status(websocket: WebSocket, task_id: str):
    """ Zwraca status zadania w czasie rzeczywistym. """
    # Obsługuje subskrypcję Redis Pub/Sub i przesyła aktualizacje do klienta WebSocket.
    await websocket.accept()
    pubsub = redis_client.pubsub()
    await pubsub.subscribe(f"channel:{task_id}")

    # Sprawdzenie, czy zadanie już zakończyło się przed rozpoczęciem subskrypcji
    try:
        existing_status = await redis_client.get(f"task:{task_id}:status")
        if existing_status == "SUCCESS":
            existing_res = await redis_client.get(f"task:{task_id}:result")
            await websocket.send_text(json.dumps({
                "status": "SUCCESS",
                "result": json.loads(existing_res) if existing_res else {}
            }))
            return
        if existing_status == "FAILED":
            await websocket.send_text(json.dumps({"status": "FAILED", "error": "Zadanie zakończyło się błędem."}))
            return

        # Nasłuchiwanie na kanał Pub/Sub i przesyłanie aktualizacji do klienta WebSocket
        async for message in pubsub.listen():
            if message["type"] == "message":
                data = message["data"]
                await websocket.send_text(data)

                # Jeśli status jest końcowy, zamknij połączenie WebSocket
                try:
                    parsed = json.loads(data) if isinstance(data, str) else {}
                    msg_status = parsed.get("status", "")
                except JSONDecodeError:
                    msg_status = ""

                if msg_status in {"SUCCESS", "FAILED", "SUKCES", "NIEPOWODZENIE"} or any(
                    s in str(data) for s in ("SUCCESS", "FAILED", "SUKCES", "NIEPOWODZENIE")
                ):
                    break
    except WebSocketDisconnect:
        logger.info(f"WebSocket {task_id} rozłączony przez klienta.")
    finally:
        # W razie błędu zamykamy subskrypcje i połączenia WebSocket, żeby uniknąć wycieków pamięci i blokowania zasobów
        await pubsub.unsubscribe(f"channel:{task_id}")
        await pubsub.close()


@app.post("/re-evaluate-box")
async def re_evaluate_box(
    document_id: str = Form(...),
    box: str = Form(...),
    language: str = Form("pl"),
    user_id: str = Form("default_user"),
    replaced_word_ids: str = Form("[]"),
    authorization: Optional[str] = Header(default=None),
):
    """ Ponownie uruchamia inferencję kaskady dla scalonej lub podzielonej ramki słowa i aktualizuje historię. """
    resolved_user_id = resolve_user_id(user_id, authorization)

    # Dla bezpieczeństwa walidujemy dane wejściowe, aby uniknąć błędów w Workerze i w bazie danych
    try:
        parsed_box = [int(round(float(v))) for v in json.loads(box)]
        if len(parsed_box) != 4:
            raise ValueError("Nieprawidłowa liczba współrzędnych ramki.")
        old_ids = json.loads(replaced_word_ids)
        if not isinstance(old_ids, list):
            old_ids = []
    except (JSONDecodeError, TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Błędny format pola 'box' lub 'replaced_word_ids'.")

    """ Próbujemy uruchomić zadanie w Workerze i czekamy na wynik, aby zaktualizować historię predykcji w bazie danych.
        W razie błędu zwracamy odpowiedni komunikat HTTP. """
    try:
        task = await asyncio.to_thread(
            celery_app.send_task,
            "worker.reevaluate_box",
            args=[document_id, parsed_box, language, resolved_user_id]
        )
        meta = await asyncio.to_thread(task.get, timeout=12)

        # Aktualizacja historii predykcji w MongoDB wraz z pełnymi metrykami CapsNet
        new_word_entry = {
            "word_id": meta.get("word_id", f"reeval_{uuid.uuid4().hex[:8]}"),
            "box": parsed_box,
            "final_result": meta.get("final_result", ""),
            "crnn_result": meta.get("crnn_result", ""),
            "capsnet_result": meta.get("capsnet_result", ""),
            "confidence": float(meta.get("confidence", 0.0)),
            "uncertainty_mask": meta.get("uncertainty_mask", []),
            "uncertain_zones": meta.get("uncertain_zones", []),
            "routed_to_capsnet": bool(meta.get("routed_to_capsnet", False)),
            "caps_routed_count": int(meta.get("caps_routed_count", 0)),
            "caps_changed_count": int(meta.get("caps_changed_count", 0)),
            "caps_forced_lc_count": int(meta.get("caps_forced_lc_count", 0)),
            "uncertainty_source": str(meta.get("uncertainty_source", "none")),
            "uncertainty_sources": meta.get("uncertainty_sources", []),
            "audit_trail": meta.get("audit_trail", []),
        }

        # Jeśli istnieją stare identyfikatory słów, usuwamy je z historii predykcji, aby uniknąć duplikatów i nieaktualnych danych
        if old_ids:
            await state["db"].prediction_history.update_one(
                {"user_id": resolved_user_id, "data.document_id": document_id},
                {"$pull": {"data.words": {"word_id": {"$in": old_ids}}}}
            )
        await state["db"].prediction_history.update_one(
            {"user_id": resolved_user_id, "data.document_id": document_id},
            {"$push": {"data.words": new_word_entry}}
        )

        return {"status": "success", "meta": meta}
    except Exception as e:
        logger.error(f"Błąd ponownej inferencji wycinka ({document_id}): {e}")
        raise HTTPException(status_code=502, detail="Nie udało się ponownie rozpoznać wycinka w Workerze.")


if __name__ == "__main__":
    # Dodajemy obsługę SSL, jeśli pliki certyfikatu i klucza istnieją. W przeciwnym razie uruchamiamy bez SSL
    ssl_key = os.getenv("SSL_KEYFILE", "./key.pem")
    ssl_cert = os.getenv("SSL_CERTFILE", "./cert.pem")
    ssl_kwargs = (
        {"ssl_keyfile": ssl_key, "ssl_certfile": ssl_cert}
        if os.path.exists(ssl_key) and os.path.exists(ssl_cert)
        else {}
    )

    # Uruchamiamy serwer Uvicorn z FastAPI, obsługując zarówno HTTP, jak i HTTPS w zależności od dostępności certyfikatów
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        **ssl_kwargs
    )