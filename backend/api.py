from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
from ml_engine import MLEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="SDS Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = MLEngine()

@app.on_event("startup")
def startup_event():
    logger.info("Запуск бэкенда. Инициализация ML Engine...")
    engine.load_data_and_models()

@app.get("/api/routes")
def get_routes():
    return engine.get_available_routes()

@app.get("/api/forecast")
def get_forecast(route_id: str = Query("route_404"), current_time: str = Query(None)):
    """
    Основной метод получения данных графиков
    """
    # Если фронт передал время, мы могли бы его использовать, 
    # но ml_engine сам управляет виртуальным временем. 
    return engine.get_dashboard_data(route_id)

@app.post("/api/advance_time")
def advance_time():
    """
    Сдвиг виртуального времени на 30 мин
    """
    new_time = engine.advance_time(minutes=30)
    return {
        "status": "ok", 
        "new_time": new_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    }

class DispatchRequest(BaseModel):
    route_id: str
    trucks: int

@app.post("/api/dispatch")
def dispatch_trucks(req: DispatchRequest):
    """
    Имитация вызова логистики
    """
    logger.info(f"DISPATCH ACTIVATED: Отправлено {req.trucks} машин на маршрут {req.route_id}")
    return {"status": "success", "message": f"Заявка на {req.trucks} машин отправлена"}
