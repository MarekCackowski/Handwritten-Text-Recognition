import html
from tqdm import tqdm
import os
import csv
from datetime import datetime
import json
import sys
import requests
import random
import Levenshtein
from pathlib import Path
from PyQt5.QtCore import Qt, QRectF, QUrl, QTimer
from PyQt5.QtGui import QBrush, QColor, QPen, QPixmap, QDesktopServices
from PyQt5.QtWebSockets import QWebSocket
from PyQt5.QtWidgets import (QApplication, QFileDialog, QGraphicsRectItem,
                             QGraphicsScene, QGraphicsView, QHBoxLayout,
                             QInputDialog, QLabel, QLineEdit, QMainWindow,
                             QMessageBox, QPushButton, QVBoxLayout, QWidget,
                             QProgressBar, QComboBox, QCheckBox,
                             QDialog, QGridLayout, QToolButton)

COLOR_VETO = "#673ab7"  # Fioletowy
COLOR_HIGH_CONF = "#388e3c"  # Zielony
COLOR_LOW_CONF = "#f57c00"  # Pomarańczowy
COLOR_UNCERTAIN = QColor(255, 235, 59, 100)  # Żółty przezroczysty

CONFIG_FILE = Path.home() / ".htr_client_config"

def get_api_url():
    """ Pobiera URL do configu. """
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r") as f:
            return f.read().strip()
    return "http://localhost:8000"

def save_api_url(url):
    """ Zapisuje config po zmianach. """
    with open(CONFIG_FILE, "w") as f:
        f.write(url)


class WordBoxItem(QGraphicsRectItem):
    """ Ramka słowa z dynamicznym Tooltipem i podświetlaniem fragmentów niepewnych. """
    def __init__(self, x, y, w, h, meta, main_window=None, document_id=None):
        super().__init__(QRectF(x, y, w, h))
        self.main_window = main_window
        self.document_id = document_id
        self.word_id = meta.get('word_id', '')
        self.crnn_result = meta.get('crnn_result', '-')
        self.capsnet_result = meta.get('capsnet_result', '-')
        self.current_text = meta.get('final_result', '')
        self.confidence = float(meta.get('confidence', meta.get('hybrid_confidence', 0.0)))

        # Metadane diagnostyczne kaskady CapsNet i niepewności
        self.routed_to_capsnet = bool(meta.get('routed_to_capsnet', False))
        self.caps_routed_count = int(meta.get('caps_routed_count', 0))
        self.caps_changed_count = int(meta.get('caps_changed_count', 0))
        self.caps_forced_lc_count = int(meta.get('caps_forced_lc_count', 0))
        self.uncertainty_source = str(meta.get('uncertainty_source') or 'none')
        self.audit_trail = meta.get('audit_trail') if isinstance(meta.get('audit_trail'), list) else []

        is_caps_intervened = (
            bool(meta.get('veto_active', False))
            or self.caps_changed_count > 0
            or self.caps_forced_lc_count > 0
        )
        is_onnx = meta.get('mode') == 'onnx'
        color = (
            COLOR_VETO if is_caps_intervened
            else (COLOR_HIGH_CONF if self.confidence > 0.85 else COLOR_LOW_CONF)
        )

        # Ustawienia wizualne ramki słowa
        self.setPen(QPen(QColor(color), 3 if is_caps_intervened else 2))
        fill_color = QColor(color).lighter(170)
        fill_color.setAlpha(40)
        self.setBrush(QBrush(fill_color))
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsRectItem.ItemIsSelectable, True)

        # Opis aktywnej ścieżki inferencji i ewentualnej interwencji CapsNet
        if self.routed_to_capsnet:
            self.engine_str = "<span style='color:#673ab7;'>CRNN + CapsNet + ByT5</span>"
        elif is_onnx:
            self.engine_str = "<span style='color:blue;'>ONNX</span>"
        else:
            self.engine_str = "<span style='color:green;'>CRNN + ByT5 (Fast-Track)</span>"

        if self.caps_forced_lc_count > 0:
            self.veto_tag = "<br><b style='color:#d32f2f;'>[CapsNet: wymuszono '~']</b>"
        elif is_caps_intervened:
            self.veto_tag = "<br><b style='color:#673ab7;'>[Korekta CapsNet]</b>"
        else:
            self.veto_tag = ""

        self.update_tooltip()

        # Tworzenie prostokątów dla niepewnych fragmentów słowa
        self.uncertain_rects = []
        zones = list(meta.get('uncertain_zones', []))
        if not zones:
            mask = meta.get('uncertainty_mask', [])
            if mask:
                total_steps = len(mask)
                start_idx = None
                for idx, flag in enumerate(mask):
                    if flag and start_idx is None:
                        start_idx = idx
                    elif not flag and start_idx is not None:
                        zones.append({'x': start_idx / total_steps, 'w': (idx - start_idx) / total_steps})
                        start_idx = None
                if start_idx is not None:
                    zones.append({'x': start_idx / total_steps, 'w': (total_steps - start_idx) / total_steps})

        # Jeśli brak stref cząstkowych, ale słowo ma niską pewność lub interwencję CapsNet, podświetlamy całość
        if not zones and (self.confidence <= 0.85 or is_caps_intervened or self.uncertainty_source != 'none'):
            zones.append({'x': 0.0, 'w': 1.0})

        for zone in zones:
            zx = x + (float(zone['x']) * w)
            zw = max(2.0, float(zone['w']) * w)
            clamped_w = min(zw, max(0.0, (x + w) - zx))
            if clamped_w <= 0.0:
                continue
            rect = QGraphicsRectItem(QRectF(zx, y, clamped_w, h), parent=self)
            rect.setBrush(QBrush(COLOR_UNCERTAIN))
            rect.setPen(Qt.NoPen)
            rect.setOpacity(0.55)
            self.uncertain_rects.append(rect)

    def update_tooltip(self):
        """ Aktualizuje tooltip z wynikami kaskady oraz diagnostyką CapsNet. """
        crnn_safe = html.escape(str(self.crnn_result))
        caps_safe = html.escape(str(self.capsnet_result))
        final_safe = html.escape(str(self.current_text))
        source_safe = html.escape(str(self.uncertainty_source))

        caps_diag_html = ""
        if self.routed_to_capsnet:
            caps_diag_html += (
                f"<br><b>CapsNet routing:</b> Tak "
                f"(grupy: {self.caps_routed_count}, zmiany: {self.caps_changed_count}, '~': {self.caps_forced_lc_count})"
            )
        if self.uncertainty_source != 'none':
            caps_diag_html += f"<br><b>Źródło niepewności:</b> {source_safe}"

        audit_details = [
            html.escape(str(entry.get("crnn+capsnet result:", "")))
            for entry in self.audit_trail
            if isinstance(entry, dict) and entry.get("routed_to_capsnet")
        ]
        if audit_details:
            caps_diag_html += f"<br><b>Audyt znaków:</b> {' | '.join(audit_details[:3])}"

        self.setToolTip(
            f"<div style='font-family: Arial;'>"
            f"<b>Silnik:</b> {self.engine_str}{self.veto_tag}<br><hr>"
            f"<b>crnn result:</b> {crnn_safe}<br>"
            f"<b>crnn+capsnet result:</b> {caps_safe}<br>"
            f"<b>Pewność:</b> {self.confidence * 100:.1f}%"
            f"{caps_diag_html}<br><hr>"
            f"<b>final result:</b> <span style='font-size:14px;'>{final_safe}</span>"
            f"</div>"
        )

    def hoverEnterEvent(self, event):
        """ Podświetla wszystkie niepewne fragmenty słowa, gdy kursor znajduje się nad nim """
        for r in self.uncertain_rects:
            r.setOpacity(1.0)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        """ Przywraca przezroczystość niepewnych fragmentów słowa, gdy kursor opuszcza obszar """
        for r in self.uncertain_rects:
            r.setOpacity(0.55)
        super().hoverLeaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        """ Otwiera okno dialogowe do ręcznej edycji tekstu słowa. """
        if self.main_window:
            self.main_window.prompt_feedback(self)

    def update_result(self, new_text):
        """ Aktualizuje wynik słowa i tooltip po ręcznej edycji. """
        self.current_text = new_text
        self.confidence = 1.0
        self.uncertainty_source = 'none'
        self.caps_forced_lc_count = 0
        self.veto_tag = ""
        self.update_tooltip()
        self.setPen(QPen(QColor(COLOR_HIGH_CONF), 2))
        fill_color = QColor(COLOR_HIGH_CONF).lighter(170)
        fill_color.setAlpha(60)
        self.setBrush(QBrush(fill_color))
        for r in self.uncertain_rects:
            r.hide()
        self.uncertain_rects.clear()

    def contextMenuEvent(self, event):
        """ Tworzy menu kontekstowe z opcjami scalania i dzielenia słów. """
        from PyQt5.QtWidgets import QMenu
        menu = QMenu()

        merge_action = menu.addAction("Scal zaznaczone")
        split_action = menu.addAction("Podziel")

        action = menu.exec_(event.screenPos())

        if action == merge_action:
            if self.main_window:
                self.main_window.merge_selected_boxes()
        elif action == split_action:
            if self.main_window:
                self.main_window.split_box(self)
                

class MemoryGameDialog(QDialog):
    """ Mini-gra zabijająca czas podczas długiej inferencji kaskady HTR. """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Analiza przesłanego tekstu trwa. Zagraj w Memory!")
        self.setFixedSize(320, 320)
        
        # Blokuje klikanie w główne okno, ale pozwala działać WebSocketom w tle
        self.setWindowModality(Qt.WindowModal) 
        
        self.layout = QGridLayout(self)
        self.emojis = ['🤖', '🤖', '📝', '📝', '🔍', '🔍', '🧠', '🧠', '⚡', '⚡', '📚', '📚']
        random.shuffle(self.emojis)
        
        self.buttons = []
        self.first_btn = None
        self.matches = 0
        self.lock = False

        for i in range(12):
            btn = QToolButton()
            btn.setFixedSize(70, 70)
            btn.setStyleSheet("font-size: 30px; background-color: #333; border-radius: 8px;")
            btn.clicked.connect(lambda checked, idx=i: self.on_card_click(idx))
            self.layout.addWidget(btn, i // 4, i % 4)
            self.buttons.append(btn)

    def on_card_click(self, idx):
        if self.lock or self.buttons[idx].text() != "":
            return
            
        btn = self.buttons[idx]
        btn.setText(self.emojis[idx])
        btn.setStyleSheet("font-size: 30px; background-color: #fff; color: #000; border-radius: 8px;")

        if self.first_btn is None:
            self.first_btn = (idx, btn)
        else:
            self.lock = True
            first_idx, first_b = self.first_btn
            
            if self.emojis[first_idx] == self.emojis[idx]:
                self.matches += 1
                self.first_btn = None
                self.lock = False
                if self.matches == 6:
                    self.setWindowTitle("Wygrana! Czekam na resztę danych.")
            else:
                QTimer.singleShot(800, lambda: self.hide_cards(first_b, btn))

    def hide_cards(self, b1, b2):
        for b in (b1, b2):
            b.setText("")
            b.setStyleSheet("font-size: 30px; background-color: #333; border-radius: 8px;")
        self.first_btn = None
        self.lock = False


class HTRMainWindow(QMainWindow):
    """ Główny panel sterowania logiką. """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kaskadowy System HTR - Panel Eksperymentalny")
        self.setGeometry(100, 100, 1100, 850)

        # Konfiguracja API
        self.api_url = get_api_url() 
        self.access_token = None
        self.file_list = []
        self.current_file_idx = 0
        self.current_task_id = None
        self.session_doc_ids = []
        self.memory_game = None  # Referencja do okna gry
        self._awaiting_ws_result = False

        # Komponenty interfejsu
        self.user_id_input = None
        self.password_input = None
        self.lang_combo = None
        self.progress_bar = None
        self.btn_adapt = None
        self.scene = None
        self.view = None
        self.btn_load = None
        self.btn_next = None
        self.btn_pdf = None
        self.status = None
        self.btn_login = None

        self.init_ui()

        # Websocket do zarządzania aktualizacjami stanu zadania
        self.websocket = QWebSocket()
        self.websocket.textMessageReceived.connect(self.on_websocket_message)
        self.websocket.disconnected.connect(self.on_websocket_disconnected)
        self.websocket.error.connect(self.on_websocket_error)

        # Zmienne do Live Evaluation podczas sesji
        self.total_chars = 0
        self.total_char_errors = 0
        self.total_words = 0
        self.total_word_errors = 0

    def init_ui(self):
        """ Inicjalizacja interfejsu użytkownika. """
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Panel górny: Logowanie, Adaptacja i Język
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Login:"))

        self.user_id_input = QLineEdit("user_01")
        self.user_id_input.setFixedWidth(80)
        top_bar.addWidget(self.user_id_input)

        # Zabezpieczenie przed brakiem inicjalizacji zmiennej
        if not hasattr(self, 'password_input') or self.password_input is None:
            self.password_input = QLineEdit()
            
        # Pole na hasło
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_input.setPlaceholderText("Hasło")
        self.password_input.setFixedWidth(100)
        top_bar.addWidget(self.password_input)

        # Przycisk logowania
        self.btn_login = QPushButton("Zaloguj")
        self.btn_login.clicked.connect(self.login_to_api)
        top_bar.addWidget(self.btn_login)

        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["Polski", "English"])
        top_bar.addWidget(self.lang_combo)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 15)
        top_bar.addWidget(self.progress_bar)

        self.btn_adapt = QPushButton("Adaptuj Model")
        self.btn_adapt.clicked.connect(self.trigger_adaptation)
        self.btn_adapt.setEnabled(False)
        top_bar.addWidget(self.btn_adapt)
        
        # Przełącznik trybu testowego
        self.test_mode_cb = QCheckBox("Tryb testowy")
        top_bar.addWidget(self.test_mode_cb)

        # Opcjonalna Analiza Układu (Tabele/Kolumny)
        self.layout_cb = QCheckBox("Złożony układ (Tabele/Kolumny)")
        top_bar.addWidget(self.layout_cb)

        # Miejsce na metryki sesji (domyślnie ukryte)
        self.metrics_label = QLabel("Metryki sesji: Czekam na pierwszą korektę.")
        self.metrics_label.setStyleSheet("color: gray; font-size: 11px; margin-left: 10px;")
        self.metrics_label.hide() 
        top_bar.addWidget(self.metrics_label)
        
        # Przycisk resetowania metryk sesji testowej
        self.btn_reset_metrics = QPushButton("Resetuj")
        self.btn_reset_metrics.setStyleSheet("font-size: 10px; padding: 2px;")
        self.btn_reset_metrics.hide()
        self.btn_reset_metrics.clicked.connect(self.reset_metrics)
        top_bar.addWidget(self.btn_reset_metrics)

        # Odkryj/ukryj elementy, gdy klikamy checkbox
        self.test_mode_cb.stateChanged.connect(
            lambda state: (self.metrics_label.setVisible(state == Qt.Checked),
                           self.btn_reset_metrics.setVisible(state == Qt.Checked))
        )

        # Pasek do głównego ekranu
        layout.addLayout(top_bar)

        # Widok graficzny
        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)

        self.view.setMouseTracking(True)
        viewport = self.view.viewport()
        if viewport is not None:
            viewport.setMouseTracking(True)

        layout.addWidget(self.view)

        # Przyciski sterowania
        btn_layout = QHBoxLayout()
        self.btn_load = QPushButton("Wczytaj Obrazy")
        self.btn_load.clicked.connect(self.load_images)
        self.btn_load.setEnabled(False)  # Zablokowane do czasu zalogowania
        btn_layout.addWidget(self.btn_load)

        self.btn_next = QPushButton("Analizuj Stronę")
        self.btn_next.clicked.connect(self.process_page)
        self.btn_next.setEnabled(False)
        btn_layout.addWidget(self.btn_next)

        self.btn_pdf = QPushButton("Eksportuj PDF")
        self.btn_pdf.clicked.connect(self.export_pdf)
        self.btn_pdf.setEnabled(False)
        btn_layout.addWidget(self.btn_pdf)
        
        self.btn_stats = QPushButton("Pokaż Statystyki Sesji")
        self.btn_stats.setToolTip("Pokazuje aktualne CER/WER dla tej sesji.")
        self.btn_stats.clicked.connect(self.display_session_summary)
        btn_layout.addWidget(self.btn_stats)

        self.btn_server = QPushButton("Zmień Serwer API")
        self.btn_server.clicked.connect(self.change_server_address)
        btn_layout.addWidget(self.btn_server)

        layout.addLayout(btn_layout)

        self.status = QLabel("Oczekuję na logowanie.")
        layout.addWidget(self.status)

    def export_pdf(self):
        """ Generuje zbiorczy raport PDF ze wszystkich przeanalizowanych stron w sesji. """
        if not self.access_token:
            QMessageBox.warning(self, "Błąd", "Musisz się najpierw zalogować!")
            return
        unique_docs = list(dict.fromkeys(self.session_doc_ids))
        if not unique_docs:
            QMessageBox.information(self, "Eksport PDF", "Brak przeanalizowanych stron do wyeksportowania.")
            return

        self.btn_pdf.setEnabled(False)
        self.status.setText("Generowanie raportu PDF w chmurze.")
        QApplication.processEvents()
        try:
            payload = {"document_ids": unique_docs, "user_id": self.user_id_input.text().strip() or "default_user"}
            r = requests.post(f"{self.api_url}/generate-pdf", json=payload, headers={"Authorization": f"Bearer {self.access_token}"}, timeout=30)
            r.raise_for_status()
            download_url = r.json().get("download_url")
            if download_url:
                QDesktopServices.openUrl(QUrl(download_url))
                self.status.setText("Raport PDF wygenerowany.")
        except requests.RequestException as e:
            self.status.setText(f"Błąd generowania PDF: {e}")
            QMessageBox.critical(self, "Błąd PDF", f"Nie udało się wygenerować raportu PDF:\n{e}")
        finally:
            self.btn_pdf.setEnabled(True)

    def reset_metrics(self):
        """ Zeruje statystyki sesji testowej. """
        self.total_chars = 0
        self.total_char_errors = 0
        self.total_words = 0
        self.total_word_errors = 0
        self.metrics_label.setText("CER: 0.00% | WER: 0.00%")
        self.status.setText("Statystyki sesji testowej zostały zresetowane.")

    def login_to_api(self):
        """ Autoryzacja i pobranie tokena z serwera. """
        try:
            data = {
                "username": self.user_id_input.text().strip(),
                "password": self.password_input.text()
            }
            # OAuth2 w FastAPI wymaga zwykłego wysłania 'data' (x-www-form-urlencoded)
            r = requests.post(f"{self.api_url}/token", data=data, timeout=10)

            if r.status_code == 200:
                self.access_token = r.json().get("access_token")
                self.status.setText(f"Zalogowano jako {data['username']}. System gotowy.")
                self.btn_load.setEnabled(True)  # Odblokowujemy aplikację
                self.btn_adapt.setEnabled(True)
                self.btn_pdf.setEnabled(True)
            else:
                self.status.setText("Błąd logowania. Nieprawidłowe hasło?")
                QMessageBox.warning(self, "Błąd", "Logowanie nie powiodło się.")
        except Exception as e:
            self.status.setText(f"Błąd połączenia z serwerem: {e}")

    def load_images(self):
        """ Otwiera okno dialogowe do wyboru plików obrazów. """
        files, _ = QFileDialog.getOpenFileNames(self, "Wybierz skany", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if files:
            self.file_list = sorted(files)
            self.current_file_idx = 0
            self.status.setText(f"Załadowano {len(self.file_list)} plików.")
            self.btn_next.setEnabled(True)

    def process_page(self):
        """ Wysyła aktualnie wybrany obraz do chmury i oczekuje na wynik. """
        if not self.access_token:
            QMessageBox.warning(self, "Błąd", "Musisz się najpierw zalogować!")
            return

        if self.current_file_idx >= len(self.file_list):
            return

        path = self.file_list[self.current_file_idx]
        self.scene.clear()
        self.scene.addPixmap(QPixmap(path))

        try:
            self.status.setText("Wysyłanie do chmury.")
            self.btn_next.setEnabled(False)

            with open(path, 'rb') as f:
                files = {'file': f}

                # Wysyłanie informacji o złożonym układzie
                data = {
                    'user_id': self.user_id_input.text().strip() or "default_user",
                    'language': "pl" if self.lang_combo.currentIndex() == 0 else "en",
                    'complex_layout': 'true' if self.layout_cb.isChecked() else 'false'
                }
                headers = {"Authorization": f"Bearer {self.access_token}"}
                r = requests.post(f"{self.api_url}/process-document", files=files, data=data, headers=headers, timeout=15)

            if r.status_code == 200:
                self.current_task_id = r.json().get('task_id')

                ws_base = self.api_url.replace("https://", "wss://").replace("http://", "ws://")
                ws_url = f"{ws_base}/ws/status/{self.current_task_id}"

                if int(self.websocket.state()) != 0:
                    self.websocket.abort()
                self._awaiting_ws_result = True
                self.websocket.open(QUrl(ws_url))
                self.status.setText("Inicjalizacja modułu wizyjnego CRNN.")
                
                # Uruchomienie ekranu ładowania
                if self.memory_game:
                    self.memory_game.close()
                self.memory_game = MemoryGameDialog(self)
                self.memory_game.show()

            else:
                self.status.setText(f"Błąd API: {r.status_code}")
                self.btn_next.setEnabled(True)
        except Exception as e:
            self._awaiting_ws_result = False
            self.status.setText(f"Błąd połączenia: {str(e)}")
            self.btn_next.setEnabled(True)

    def on_websocket_message(self, message):
        """ Obsługuje wiadomości z WebSocketu, aktualizując status i renderując wyniki. """
        try:
            data = json.loads(message)

            if data.get('status') == 'SUCCESS':
                self._awaiting_ws_result = False
                self.websocket.close()
                
                # Zamknięcie okna gry, gdy zadanie dobiegnie końca
                if self.memory_game and self.memory_game.isVisible():
                    self.memory_game.accept()
                    
                self.render_results(data.get('result'))
                self.current_file_idx += 1
                has_more = self.current_file_idx < len(self.file_list)
                self.btn_next.setEnabled(has_more)
                self.status.setText("Analiza gotowa. Sukces kaskady HTR!" if has_more else "Przetworzono wszystkie strony.")

            elif data.get('status') == 'FAILED':
                self._awaiting_ws_result = False
                self.websocket.close()
                
                # Zamknięcie okna w przypadku awarii chmury
                if self.memory_game and self.memory_game.isVisible():
                    self.memory_game.reject()
                    
                self.btn_next.setEnabled(self.current_file_idx < len(self.file_list))
                self.status.setText("Wystąpił błąd podczas analizy w chmurze.")
                QMessageBox.critical(self, "Błąd", "Nie udało się przeanalizować dokumentu. Zobacz logi serwera.")

        except Exception as e:
            tqdm.write(f'Błąd przetwarzania wiadomości WebSocket: {e}')

    def on_websocket_error(self, socket_error):
        """ Obsługuje błędy gniazda WebSocket. """
        if self._awaiting_ws_result:
            self._awaiting_ws_result = False
            if self.memory_game and self.memory_game.isVisible():
                self.memory_game.reject()
            self.btn_next.setEnabled(self.current_file_idx < len(self.file_list))
            self.status.setText(f"Błąd WebSocket: {socket_error}")

    def on_websocket_disconnected(self):
        """ Odblokowuje UI po zerwaniu połączenia WebSocket. """
        if self._awaiting_ws_result:
            self._awaiting_ws_result = False
            if self.memory_game and self.memory_game.isVisible():
                self.memory_game.reject()
            self.btn_next.setEnabled(self.current_file_idx < len(self.file_list))
            self.status.setText("Połączenie WebSocket zostało przerwane.")

    def render_results(self, data):
        """ Renderuje wyniki analizy na scenie graficznej. """
        if not isinstance(data, dict):
            self.status.setText("Otrzymano nieprawidłowe dane wyników z serwera.")
            return

        doc_id = data.get('document_id')
        if doc_id:
            self.session_doc_ids.append(doc_id)

        for w in data.get('words', []):
            if not isinstance(w, dict):
                continue
            box = w.get('box')
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            x, y, width, height = [float(v) for v in box]
            item = WordBoxItem(x, y, width, height, w, self, doc_id)
            self.scene.addItem(item)

    def prompt_feedback(self, box):
        """ Otwiera okno dialogowe do ręcznej korekty tekstu słowa i wysyła feedback do serwera. """
        # Zapisujemy wynik modelu, zanim użytkownik go zmieni
        original_text = box.current_text 
        
        # Wypełniamy okienko zapisanym wcześniej oryginalnym tekstem
        text, ok = QInputDialog.getText(self, "Korekta", "Popraw tekst:", QLineEdit.EchoMode.Normal, original_text)
        
        if ok and text:
            try:
                # Oczyszczamy teksty ze zbędnych białych znaków na brzegach
                ground_truth = text.strip()
                model_pred = original_text.strip()
                
                # Obliczenia metryk i logowanie (tylko w trybie testowym)
                if hasattr(self, 'test_mode_cb') and self.test_mode_cb.isChecked():
                    # CER
                    char_dist = Levenshtein.distance(model_pred, ground_truth)
                    self.total_char_errors += char_dist
                    self.total_chars += max(len(ground_truth), 1) # max by uniknąć dzielenia przez 0
                    
                    # WER
                    orig_words = model_pred.split()
                    gt_words = ground_truth.split()

                    # Uproszczone liczenie błędów na poziomie słów
                    word_dist = sum(1 for o, c in zip(orig_words, gt_words) if o != c) + abs(len(orig_words) - len(gt_words))
                    self.total_word_errors += word_dist
                    self.total_words += max(len(gt_words), 1)
                    
                    # Aktualizacja UI
                    cer = (self.total_char_errors / self.total_chars) * 100
                    wer = (self.total_word_errors / self.total_words) * 100
                    self.metrics_label.setText(f"Bieżąca sesja » CER: {cer:.2f}% | WER: {wer:.2f}%")

                    # Automatyczny zapis do pliku CSV
                    log_file = "test_metrics_log.csv"
                    file_exists = os.path.isfile(log_file)
                    with open(log_file, mode='a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(["Czas", "Oryginał (Model)", "Korekta (Ground Truth)", "CER (%)", "WER (%)"])
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        writer.writerow([timestamp, model_pred, ground_truth, f"{cer:.2f}", f"{wer:.2f}"])

                box_rect = box.rect()
                resolved_user_id = self.user_id_input.text().strip() or "default_user"
                
                # Zmiana struktury pod wymogi backendu
                payload = {
                    'user_id': resolved_user_id,
                    'document_id': box.document_id,
                    'word_id': box.word_id,  # Wysyłamy ID słowa
                    'correct_text': ground_truth, 
                    'box': json.dumps([box_rect.x(), box_rect.y(), box_rect.width(), box_rect.height()]) # Jako string
                }

                headers = {"Authorization": f"Bearer {self.access_token}"}
                
                # Używamy parametru 'data=' zamiast 'json='
                response = requests.post(f"{self.api_url}/submit-feedback", data=payload, headers=headers, timeout=10)
                response.raise_for_status()

                # Aktualizujemy interfejs nowym tekstem
                box.update_result(ground_truth)
                self.progress_bar.setValue(min(self.progress_bar.value() + 1, 15))
                self.status.setText("Korekta została pomyślnie wysłana i zapisana.")

            except Exception as e:
                tqdm.write(f'Błąd feedbacku: {e}')
                self.status.setText("Wystąpił błąd podczas wysyłania korekty.")

    def trigger_adaptation(self):
        """ Uruchamia proces adaptacji modelu w tle na serwerze. """
        if not self.access_token:
            QMessageBox.warning(self, "Błąd", "Zaloguj się najpierw.")
            return

        # Pobieramy dane użytkownika i język z interfejsu
        headers = {"Authorization": f"Bearer {self.access_token}"}
        user_id = self.user_id_input.text().strip() or "default_user"
        language = "pl" if self.lang_combo.currentIndex() == 0 else "en"

        # Wysyłamy żądanie POST do endpointu adaptacji
        try:
            r = requests.post(
                f"{self.api_url}/trigger-adaptation/{user_id}",
                params={"language": language},
                headers=headers,
                timeout=10
            )
            r.raise_for_status()
            resp_data = r.json()

            # Sprawdzamy status odpowiedzi i informujemy użytkownika
            if resp_data.get("status") == "busy":
                QMessageBox.warning(
                    self,
                    "Adaptacja",
                    resp_data.get("message", "Proces adaptacji już trwa.")
                )
            else:
                self.progress_bar.setValue(0)
                self.status.setText(f"Adaptacja modelu dla {user_id} ({language}) uruchomiona w tle.")
                QMessageBox.information(self, "Adaptacja", "Proces adaptacji wag rozpoczęty w tle.")
        except requests.RequestException as e:
            self.status.setText(f"Błąd uruchamiania adaptacji: {e}")
            QMessageBox.critical(self, "Błąd", f"Nie udało się uruchomić adaptacji:\n{e}")

    def change_server_address(self):
        """ Pozwala użytkownikowi zmienić adres serwera API. """
        new_url, ok = QInputDialog.getText(
            self, "Ustawienia Sieciowe",
            "Adres serwera API (wymagane https://, np. https://api.twojafirma.pl):",
            QLineEdit.EchoMode.Normal, self.api_url
        )
        if ok and new_url:
            new_url = new_url.strip()

            # Ostrzegamy, gdy adres zaczyna się od "http://" (brak szyfrowania)
            if new_url.startswith("http://") and "localhost" not in new_url and "127.0.0.1" not in new_url:
                reply = QMessageBox.warning(
                    self, "Zagrożenie Bezpieczeństwa",
                    "Próbujesz połączyć się przez niezabezpieczony protokół HTTP (np. z publicznym IP).\nTwoje hasło może zostać przechwycone!\nCzy na pewno chcesz kontynuować?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No
                )
                if reply == QMessageBox.No:
                    return

            self.api_url = new_url
            save_api_url(self.api_url)
            self.status.setText(f"Adres serwera zmieniony na: {self.api_url}")
            QMessageBox.information(self, "Sukces", "Adres API został zaktualizowany.")

    def display_session_summary(self):
        """ Oblicza i wyświetla globalne statystyki sesji dla użytkownika. """
        # Zabezpieczenie przed dzieleniem przez zero, jeśli sesja się jeszcze nie zaczęła
        if self.total_chars == 0 or self.total_words == 0:
            QMessageBox.information(
                self, 
                "Statystyki Sesji", 
                "Brak zebranych danych testowych. Rozpocznij poprawianie słów w trybie testowym."
            )
            return

        # Obliczanie statystyk na podstawie zgromadzonych błędów
        cer = (self.total_char_errors / self.total_chars) * 100
        wer = (self.total_word_errors / self.total_words) * 100

        # Konstruowanie raportu statystycznego
        stats_message = (
            f"Raport Sesji\n"
            f"Suma przetworzonych znaków: {self.total_chars}\n"
            f"Suma przetworzonych słów: {self.total_words}\n"
            f"Współczynnik błędu znakowego (CER): {cer:.2f}%\n"
            f"Współczynnik błędu słownego (WER): {wer:.2f}%\n"
            f"Status: Dane zebrane z aktywnej sesji testowej."
        )

        QMessageBox.information(self, "Globalne Statystyki HTR", stats_message)

    def _reevaluate_or_fallback(self, doc_id, box_coords, fallback_text, fallback_conf=0.5, replaced_word_ids=None):
        """ Wysyła wycinek do ponownej inferencji lub zwraca lokalne metadane, gdy endpoint nie jest dostępny. """
        if doc_id:
            try:
                # Przekazujemy do endpointu /re-evaluate-box, aby uzyskać nową inferencję dla złączonego lub podzielonego wycinka
                payload = {
                    'document_id': doc_id,
                    'box': json.dumps([int(round(v)) for v in box_coords]),
                    'language': "pl" if self.lang_combo.currentIndex() == 0 else "en",
                    'user_id': self.user_id_input.text().strip() or "default_user",
                    'replaced_word_ids': json.dumps(replaced_word_ids or [])
                }

                # Czekamy maksymalnie 15 sekund na odpowiedź, aby uniknąć blokowania UI
                response = requests.post(
                    f"{self.api_url}/re-evaluate-box",
                    data=payload,
                    headers={"Authorization": f"Bearer {self.access_token}"},
                    timeout=15
                )
                if response.status_code == 200:
                    return response.json().get('meta', {})
            except requests.RequestException as e:
                tqdm.write(f"Fallback lokalny segmentacji (brak /re-evaluate-box): {e}")

        return {
            'word_id': f"manual_{random.randint(10000, 99999)}",
            'crnn_result': fallback_text,
            'capsnet_result': fallback_text,
            'final_result': fallback_text,
            'confidence': fallback_conf
        }

    def merge_selected_boxes(self):
        """ Umożliwia złączenie błędów segmentacji, żeby w wyniku uzyskać 1 słowo. """
        selected_items = [
            item for item in self.scene.selectedItems()
            if isinstance(item, WordBoxItem)
        ]
        if len(selected_items) < 2:
            QMessageBox.warning(self, "Błąd", "Zaznacz co najmniej 2 ramki (z wciśniętym Ctrl).")
            return

        # Sortowanie ramek według pozycji w tekście
        selected_items.sort(key=lambda it: (it.rect().y() // 20, it.rect().x()))
        min_x = min(item.rect().x() for item in selected_items)
        min_y = min(item.rect().y() for item in selected_items)
        max_x = max(item.rect().x() + item.rect().width() for item in selected_items)
        max_y = max(item.rect().y() + item.rect().height() for item in selected_items)

        # Pobranie document_id z pierwszej zaznaczonej ramki (zakładamy, że wszystkie pochodzą z tego samego dokumentu)
        doc_id = selected_items[0].document_id
        merged_text = " ".join(it.current_text.strip() for it in selected_items if it.current_text.strip())
        replaced_ids = [it.word_id for it in selected_items if it.word_id]

        for item in selected_items:
            self.scene.removeItem(item)

        # Obliczenie nowego prostokąta obejmującego wszystkie zaznaczone ramki
        new_w, new_h = max_x - min_x, max_y - min_y
        self.status.setText("Trwa ponowna inferencja złączonego wycinka.")
        QApplication.processEvents()

        # Ponowna inferencja lub fallback do lokalnych metadanych
        new_meta = self._reevaluate_or_fallback(
            doc_id,
            [min_x, min_y, new_w, new_h],
            merged_text,
            replaced_word_ids=replaced_ids
        )
        final_box = WordBoxItem(min_x, min_y, new_w, new_h, new_meta, self, doc_id)
        self.scene.addItem(final_box)
        self.status.setText("Zakończono scalanie ramek.")

    def split_box(self, box_item):
        """ Dzieli pojedynczą ramkę słowa w poziomie na dwa osobne segmenty. """
        if not isinstance(box_item, WordBoxItem):
            return

        # Sprawdzenie szerokości ramki, aby uniknąć dzielenia zbyt wąskich segmentów
        rect = box_item.rect()
        if rect.width() < 10:
            QMessageBox.warning(self, "Błąd", "Ramka jest zbyt wąska, aby ją podzielić.")
            return

        # Pobranie danych z ramki i przygotowanie do podziału
        doc_id = box_item.document_id
        old_word_id = box_item.word_id
        text = box_item.current_text.strip()
        parts = text.split(maxsplit=1)
        if len(parts) == 2:
            left_text, right_text = parts
        else:
            mid_char = max(1, len(text) // 2)
            left_text, right_text = text[:mid_char], text[mid_char:]

        # Obliczenie współrzędnych dla dwóch nowych ramek
        half_w = rect.width() / 2.0
        left_coords = [rect.x(), rect.y(), half_w, rect.height()]
        right_coords = [rect.x() + half_w, rect.y(), rect.width() - half_w, rect.height()]

        # Usunięcie starej ramki i dodanie dwóch nowych
        self.scene.removeItem(box_item)
        self.status.setText("Dzielenie ramki słowa.")
        QApplication.processEvents()

        # Ponowna inferencja dla obu nowych segmentów lub fallback do lokalnych metadanych
        left_meta = self._reevaluate_or_fallback(
            doc_id,
            left_coords,
            left_text,
            replaced_word_ids=[old_word_id] if old_word_id else []
        )
        right_meta = self._reevaluate_or_fallback(doc_id, right_coords, right_text, replaced_word_ids=[])

        # Dodanie nowych ramek do sceny
        self.scene.addItem(WordBoxItem(*left_coords, left_meta, self, doc_id))
        self.scene.addItem(WordBoxItem(*right_coords, right_meta, self, doc_id))
        self.status.setText("Podzielono ramkę na dwa segmenty.")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    ex = HTRMainWindow()
    ex.show()
    sys.exit(app.exec_())