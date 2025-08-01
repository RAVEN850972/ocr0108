#!/usr/bin/env python3
"""
Графическая оболочка для OCR российских паспортов
PyQt5 + современный дизайн
"""
import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Optional
import traceback

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QTableWidget, QTableWidgetItem,
    QFileDialog, QTabWidget, QProgressBar, QScrollArea, QFrame,
    QGridLayout, QGroupBox, QSplitter, QMessageBox, QCheckBox,
    QSpinBox, QSlider, QComboBox, QLineEdit, QDialog, QDialogButtonBox
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QPropertyAnimation, 
    QEasingCurve, QRect, QSize
)
from PyQt5.QtGui import (
    QFont, QPixmap, QPalette, QColor, QIcon, QMovie, 
    QPainter, QBrush, QLinearGradient
)

# Импорт нашего OCR класса
try:
    from final_passport_ocr import RussianPassportOCR
except ImportError:
    print("Ошибка: final_passport_ocr.py не найден!")
    sys.exit(1)


class OCRWorker(QThread):
    """Воркер для обработки OCR в отдельном потоке"""
    progress = pyqtSignal(int)
    result_ready = pyqtSignal(str, dict)
    error_occurred = pyqtSignal(str, str)
    finished = pyqtSignal()
    
    def __init__(self, image_paths: List[str], settings: Dict):
        super().__init__()
        self.image_paths = image_paths
        self.settings = settings
        self.ocr = None
        
    def run(self):
        """Основной процесс обработки"""
        try:
            self.ocr = RussianPassportOCR()
            total_images = len(self.image_paths)
            
            for i, image_path in enumerate(self.image_paths):
                try:
                    # Обработка изображения
                    result = self.ocr.process_passport_image(
                        image_path, 
                        debug=self.settings.get('debug', False)
                    )
                    
                    # Отправка результата
                    self.result_ready.emit(image_path, result)
                    
                    # Обновление прогресса
                    progress = int((i + 1) / total_images * 100)
                    self.progress.emit(progress)
                    
                except Exception as e:
                    self.error_occurred.emit(image_path, str(e))
                    
        except Exception as e:
            self.error_occurred.emit("Общая ошибка", str(e))
        finally:
            self.finished.emit()


class ImagePreviewWidget(QLabel):
    """Виджет для предварительного просмотра изображений"""
    def __init__(self, image_path: str = None):
        super().__init__()
        self.image_path = image_path
        self.setMinimumSize(200, 150)
        self.setMaximumSize(300, 225)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #3498db;
                border-radius: 10px;
                background-color: #f8f9fa;
                color: #6c757d;
            }
        """)
        
        if image_path:
            self.load_image(image_path)
        else:
            self.setText("Предварительный\nпросмотр")
    
    def load_image(self, image_path: str):
        """Загрузка и отображение изображения"""
        self.image_path = image_path
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            scaled_pixmap = pixmap.scaled(
                self.size(), 
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)
            self.setToolTip(f"Файл: {os.path.basename(image_path)}")


class ResultsTable(QTableWidget):
    """Таблица для отображения результатов OCR"""
    def __init__(self):
        super().__init__()
        self.setupTable()
        
    def setupTable(self):
        """Настройка таблицы"""
        # Заголовки столбцов
        headers = [
            'Файл', 'Фамилия', 'Имя', 'Отчество', 'Серия и номер',
            'Дата выдачи', 'Дата рождения', 'Место рождения',
            'Кем выдан', 'Код подразделения', 'Адрес', 'Пол'
        ]
        
        self.setColumnCount(len(headers))
        self.setHorizontalHeaderLabels(headers)
        
        # Стилизация
        self.setStyleSheet("""
            QTableWidget {
                background-color: white;
                border: 1px solid #dee2e6;
                border-radius: 5px;
                gridline-color: #dee2e6;
            }
            QTableWidget::item {
                padding: 8px;
                border-bottom: 1px solid #dee2e6;
            }
            QTableWidget::item:selected {
                background-color: #007bff;
                color: white;
            }
            QHeaderView::section {
                background-color: #f8f9fa;
                padding: 10px;
                border: none;
                border-right: 1px solid #dee2e6;
                font-weight: bold;
            }
        """)
        
        # Автоматическая ширина столбцов
        self.resizeColumnsToContents()
        
    def add_result(self, image_path: str, data: Dict[str, str]):
        """Добавление результата в таблицу"""
        row = self.rowCount()
        self.insertRow(row)
        
        # Данные для таблицы
        values = [
            os.path.basename(image_path),
            data.get('surname', ''),
            data.get('name', ''),
            data.get('patronymic', ''),
            data.get('series_number', ''),
            data.get('issue_date', ''),
            data.get('birth_date', ''),
            data.get('birth_place', ''),
            data.get('issued_by', ''),
            data.get('department_code', ''),
            data.get('registration_address', ''),
            data.get('gender', '')
        ]
        
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))  # Подсказка при наведении
            self.setItem(row, col, item)
        
        self.resizeColumnsToContents()


class SettingsDialog(QDialog):
    """Диалог настроек обработки"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Настройки OCR")
        self.setFixedSize(400, 300)
        self.settings = {
            'debug': False,
            'confidence_threshold': 0.1,
            'enhance_image': True,
            'auto_correct': True
        }
        self.setupUI()
        
    def setupUI(self):
        """Настройка интерфейса диалога"""
        layout = QVBoxLayout()
        
        # Группа основных настроек
        main_group = QGroupBox("Основные настройки")
        main_layout = QVBoxLayout()
        
        # Режим отладки
        self.debug_checkbox = QCheckBox("Режим отладки (подробные логи)")
        self.debug_checkbox.setChecked(self.settings['debug'])
        main_layout.addWidget(self.debug_checkbox)
        
        # Улучшение изображений
        self.enhance_checkbox = QCheckBox("Улучшение качества изображений")
        self.enhance_checkbox.setChecked(self.settings['enhance_image'])
        main_layout.addWidget(self.enhance_checkbox)
        
        # Автоисправление
        self.correct_checkbox = QCheckBox("Автоматическое исправление текста")
        self.correct_checkbox.setChecked(self.settings['auto_correct'])
        main_layout.addWidget(self.correct_checkbox)
        
        main_group.setLayout(main_layout)
        layout.addWidget(main_group)
        
        # Группа продвинутых настроек
        advanced_group = QGroupBox("Продвинутые настройки")
        advanced_layout = QVBoxLayout()
        
        # Порог доверительности
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("Минимальная доверительность:"))
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setRange(1, 50)
        self.confidence_slider.setValue(int(self.settings['confidence_threshold'] * 100))
        self.confidence_label = QLabel("0.1")
        self.confidence_slider.valueChanged.connect(
            lambda v: self.confidence_label.setText(f"{v/100:.2f}")
        )
        conf_layout.addWidget(self.confidence_slider)
        conf_layout.addWidget(self.confidence_label)
        advanced_layout.addLayout(conf_layout)
        
        advanced_group.setLayout(advanced_layout)
        layout.addWidget(advanced_group)
        
        # Кнопки
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel,
            Qt.Horizontal
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
    
    def get_settings(self) -> Dict:
        """Получение настроек"""
        return {
            'debug': self.debug_checkbox.isChecked(),
            'confidence_threshold': self.confidence_slider.value() / 100,
            'enhance_image': self.enhance_checkbox.isChecked(),
            'auto_correct': self.correct_checkbox.isChecked()
        }


class PassportOCRGUI(QMainWindow):
    """Главное окно приложения"""
    
    def __init__(self):
        super().__init__()
        self.selected_images = []
        self.results = {}
        self.settings = {
            'debug': False,
            'confidence_threshold': 0.1,
            'enhance_image': True,
            'auto_correct': True
        }
        
        self.setupUI()
        self.setupStyle()
        
    def setupUI(self):
        """Настройка пользовательского интерфейса"""
        self.setWindowTitle("🔍 OCR для Российских Паспортов v2.0")
        self.setGeometry(100, 100, 1200, 800)
        
        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Основной layout
        main_layout = QVBoxLayout(central_widget)
        
        # Верхняя панель с кнопками
        self.setupTopPanel(main_layout)
        
        # Splitter для разделения областей
        splitter = QSplitter(Qt.Horizontal)
        
        # Левая панель - загрузка и предварительный просмотр
        left_panel = self.setupLeftPanel()
        splitter.addWidget(left_panel)
        
        # Правая панель - результаты
        right_panel = self.setupRightPanel()
        splitter.addWidget(right_panel)
        
        splitter.setSizes([400, 800])
        main_layout.addWidget(splitter)
        
        # Нижняя панель - прогресс и статус
        self.setupBottomPanel(main_layout)
        
    def setupTopPanel(self, main_layout):
        """Настройка верхней панели с кнопками"""
        toolbar = QFrame()
        toolbar.setFixedHeight(70)
        toolbar.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #667eea, stop:1 #764ba2);
                border-radius: 10px;
                margin: 5px;
            }
        """)
        
        toolbar_layout = QHBoxLayout(toolbar)
        
        # Кнопка загрузки одного файла
        self.btn_load_single = QPushButton("📁 Загрузить файл")
        self.btn_load_single.clicked.connect(self.load_single_image)
        
        # Кнопка загрузки нескольких файлов
        self.btn_load_multiple = QPushButton("📂 Загрузить файлы")
        self.btn_load_multiple.clicked.connect(self.load_multiple_images)
        
        # Кнопка загрузки папки
        self.btn_load_folder = QPushButton("📁 Загрузить папку")
        self.btn_load_folder.clicked.connect(self.load_folder)
        
        # Кнопка запуска обработки
        self.btn_process = QPushButton("🚀 Обработать")
        self.btn_process.clicked.connect(self.start_processing)
        self.btn_process.setEnabled(False)
        
        # Кнопка очистки
        self.btn_clear = QPushButton("🗑️ Очистить")
        self.btn_clear.clicked.connect(self.clear_all)
        
        # Кнопка настроек
        self.btn_settings = QPushButton("⚙️ Настройки")
        self.btn_settings.clicked.connect(self.show_settings)
        
        # Кнопка экспорта
        self.btn_export = QPushButton("💾 Экспорт")
        self.btn_export.clicked.connect(self.export_results)
        self.btn_export.setEnabled(False)
        
        # Добавление кнопок в layout
        for btn in [self.btn_load_single, self.btn_load_multiple, 
                   self.btn_load_folder, self.btn_process, 
                   self.btn_clear, self.btn_settings, self.btn_export]:
            btn.setFixedHeight(45)
            toolbar_layout.addWidget(btn)
        
        toolbar_layout.addStretch()
        main_layout.addWidget(toolbar)
    
    def setupLeftPanel(self) -> QWidget:
        """Настройка левой панели"""
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        # Заголовок
        title = QLabel("📤 Загруженные изображения")
        title.setFont(QFont("Arial", 12, QFont.Bold))
        left_layout.addWidget(title)
        
        # Список загруженных файлов
        self.files_list = QTextEdit()
        self.files_list.setMaximumHeight(150)
        self.files_list.setPlaceholderText("Файлы не загружены...")
        left_layout.addWidget(self.files_list)
        
        # Область предварительного просмотра
        preview_title = QLabel("🖼️ Предварительный просмотр")
        preview_title.setFont(QFont("Arial", 12, QFont.Bold))
        left_layout.addWidget(preview_title)
        
        # Скролл область для превью
        scroll_area = QScrollArea()
        scroll_widget = QWidget()
        self.preview_layout = QGridLayout(scroll_widget)
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumHeight(300)
        left_layout.addWidget(scroll_area)
        
        left_layout.addStretch()
        return left_widget
    
    def setupRightPanel(self) -> QWidget:
        """Настройка правой панели"""
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        # Заголовок
        title = QLabel("📊 Результаты OCR")
        title.setFont(QFont("Arial", 12, QFont.Bold))
        right_layout.addWidget(title)
        
        # Tabs для разных представлений результатов
        self.tabs = QTabWidget()
        
        # Вкладка таблицы
        self.results_table = ResultsTable()
        self.tabs.addTab(self.results_table, "📋 Таблица")
        
        # Вкладка JSON просмотра
        self.json_view = QTextEdit()
        self.json_view.setFont(QFont("Consolas", 10))
        self.tabs.addTab(self.json_view, "📄 JSON")
        
        right_layout.addWidget(self.tabs)
        
        return right_widget
    
    def setupBottomPanel(self, main_layout):
        """Настройка нижней панели"""
        bottom_frame = QFrame()
        bottom_frame.setFixedHeight(60)
        bottom_layout = QHBoxLayout(bottom_frame)
        
        # Прогресс бар
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        bottom_layout.addWidget(self.progress_bar)
        
        # Статус
        self.status_label = QLabel("Готов к работе")
        self.status_label.setStyleSheet("color: #28a745; font-weight: bold;")
        bottom_layout.addWidget(self.status_label)
        
        bottom_layout.addStretch()
        
        # Счетчик файлов
        self.files_count_label = QLabel("Файлов: 0")
        bottom_layout.addWidget(self.files_count_label)
        
        main_layout.addWidget(bottom_frame)
    
    def setupStyle(self):
        """Настройка стилей приложения"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f8f9fa;
            }
            
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4CAF50, stop:1 #45a049);
                border: none;
                border-radius: 8px;
                color: white;
                font-weight: bold;
                font-size: 11px;
                padding: 5px 15px;
                margin: 2px;
            }
            
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5CBF60, stop:1 #55b559);
                transform: translateY(-2px);
            }
            
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3d8b40, stop:1 #358a38);
            }
            
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
            
            QTextEdit {
                border: 2px solid #e9ecef;
                border-radius: 8px;
                padding: 8px;
                background-color: white;
                font-family: 'Segoe UI', sans-serif;
            }
            
            QGroupBox {
                font-weight: bold;
                border: 2px solid #dee2e6;
                border-radius: 8px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            
            QTabWidget::pane {
                border: 1px solid #dee2e6;
                border-radius: 8px;
                background-color: white;
            }
            
            QTabBar::tab {
                background: #e9ecef;
                border: 1px solid #dee2e6;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
            }
            
            QTabBar::tab:selected {
                background: white;
                border-bottom-color: white;
            }
            
            QProgressBar {
                border: 2px solid #dee2e6;
                border-radius: 8px;
                text-align: center;
                font-weight: bold;
            }
            
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4CAF50, stop:1 #8BC34A);
                border-radius: 6px;
            }
        """)
    
    def load_single_image(self):
        """Загрузка одного изображения"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение паспорта",
            "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tiff);;Все файлы (*)"
        )
        
        if file_path:
            self.selected_images = [file_path]
            self.update_ui_after_load()
    
    def load_multiple_images(self):
        """Загрузка нескольких изображений"""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите изображения паспортов",
            "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tiff);;Все файлы (*)"
        )
        
        if file_paths:
            self.selected_images = file_paths
            self.update_ui_after_load()
    
    def load_folder(self):
        """Загрузка всех изображений из папки"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку с изображениями"
        )
        
        if folder_path:
            # Поиск всех изображений в папке
            image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
            image_files = []
            
            for file_path in Path(folder_path).iterdir():
                if file_path.suffix.lower() in image_extensions:
                    image_files.append(str(file_path))
            
            if image_files:
                self.selected_images = image_files
                self.update_ui_after_load()
            else:
                QMessageBox.information(
                    self, 
                    "Информация", 
                    "В выбранной папке не найдено изображений"
                )
    
    def update_ui_after_load(self):
        """Обновление интерфейса после загрузки файлов"""
        # Обновляем список файлов
        files_text = "\n".join([
            f"{i+1}. {os.path.basename(path)}" 
            for i, path in enumerate(self.selected_images)
        ])
        self.files_list.setText(files_text)
        
        # Обновляем счетчик
        self.files_count_label.setText(f"Файлов: {len(self.selected_images)}")
        
        # Активируем кнопку обработки
        self.btn_process.setEnabled(True)
        
        # Обновляем предварительный просмотр
        self.update_preview()
        
        # Обновляем статус
        self.status_label.setText(f"Загружено {len(self.selected_images)} файл(ов)")
        self.status_label.setStyleSheet("color: #007bff; font-weight: bold;")
    
    def update_preview(self):
        """Обновление предварительного просмотра"""
        # Очистка старого preview
        for i in reversed(range(self.preview_layout.count())): 
            self.preview_layout.itemAt(i).widget().setParent(None)
        
        # Добавление новых превью (максимум 6)
        max_preview = min(6, len(self.selected_images))
        cols = 2
        
        for i in range(max_preview):
            row = i // cols
            col = i % cols
            
            preview_widget = ImagePreviewWidget(self.selected_images[i])
            self.preview_layout.addWidget(preview_widget, row, col)
        
        if len(self.selected_images) > 6:
            more_label = QLabel(f"... и еще {len(self.selected_images) - 6} файл(ов)")
            more_label.setAlignment(Qt.AlignCenter)
            more_label.setStyleSheet("color: #6c757d; font-style: italic;")
            self.preview_layout.addWidget(more_label, (max_preview - 1) // cols + 1, 0, 1, cols)
    
    def start_processing(self):
        """Запуск обработки OCR"""
        if not self.selected_images:
            QMessageBox.warning(self, "Предупреждение", "Сначала загрузите изображения")
            return
        
        # Подготовка UI
        self.btn_process.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Обработка...")
        self.status_label.setStyleSheet("color: #ffc107; font-weight: bold;")
        
        # Очистка предыдущих результатов
        self.results.clear()
        self.results_table.setRowCount(0)
        self.json_view.clear()
        
        # Запуск воркера
        self.worker = OCRWorker(self.selected_images, self.settings)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.result_ready.connect(self.add_result)
        self.worker.error_occurred.connect(self.handle_error)
        self.worker.finished.connect(self.processing_finished)
        self.worker.start()
    
    def add_result(self, image_path: str, data: Dict[str, str]):
        """Добавление результата обработки"""
        self.results[image_path] = data
        self.results_table.add_result(image_path, data)
        self.update_json_view()
    
    def handle_error(self, image_path: str, error_message: str):
        """Обработка ошибки"""
        self.status_label.setText(f"Ошибка при обработке {os.path.basename(image_path)}")
        self.status_label.setStyleSheet("color: #dc3545; font-weight: bold;")
        print(f"Ошибка для {image_path}: {error_message}")
    
    def processing_finished(self):
        """Завершение обработки"""
        self.btn_process.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        processed_count = len(self.results)
        total_count = len(self.selected_images)
        
        self.status_label.setText(f"Обработано {processed_count} из {total_count} файлов")
        
        if processed_count == total_count:
            self.status_label.setStyleSheet("color: #28a745; font-weight: bold;")
        else:
            self.status_label.setStyleSheet("color: #ffc107; font-weight: bold;")
    
    def update_json_view(self):
        """Обновление JSON представления"""
        if self.results:
            json_text = json.dumps(self.results, ensure_ascii=False, indent=2)
            self.json_view.setText(json_text)
    
    def show_settings(self):
        """Показ диалога настроек"""
        dialog = SettingsDialog(self)
        
        # Установка текущих настроек
        dialog.debug_checkbox.setChecked(self.settings['debug'])
        dialog.enhance_checkbox.setChecked(self.settings['enhance_image'])
        dialog.correct_checkbox.setChecked(self.settings['auto_correct'])
        dialog.confidence_slider.setValue(int(self.settings['confidence_threshold'] * 100))
        
        if dialog.exec_() == QDialog.Accepted:
            self.settings = dialog.get_settings()
            self.status_label.setText("Настройки обновлены")
    
    def export_results(self):
        """Экспорт результатов"""
        if not self.results:
            QMessageBox.information(self, "Информация", "Нет результатов для экспорта")
            return
        
        # Выбор формата экспорта
        formats = {
            "JSON файл (*.json)": "json",
            "CSV файл (*.csv)": "csv",
            "Excel файл (*.xlsx)": "xlsx"
        }
        
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Сохранить результаты",
            f"passport_results_{len(self.results)}_files",
            ";;".join(formats.keys())
        )
        
        if file_path:
            try:
                format_type = formats[selected_filter]
                
                if format_type == "json":
                    self.export_json(file_path)
                elif format_type == "csv":
                    self.export_csv(file_path)
                elif format_type == "xlsx":
                    self.export_excel(file_path)
                
                QMessageBox.information(
                    self, 
                    "Успех", 
                    f"Результаты сохранены в {file_path}"
                )
                
            except Exception as e:
                QMessageBox.critical(
                    self, 
                    "Ошибка", 
                    f"Не удалось сохранить файл:\n{str(e)}"
                )
    
    def export_json(self, file_path: str):
        """Экспорт в JSON"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
    
    def export_csv(self, file_path: str):
        """Экспорт в CSV"""
        import csv
        
        headers = [
            'Файл', 'Фамилия', 'Имя', 'Отчество', 'Серия и номер',
            'Дата выдачи', 'Дата рождения', 'Место рождения',
            'Кем выдан', 'Код подразделения', 'Адрес', 'Пол'
        ]
        
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            
            for image_path, data in self.results.items():
                row = [
                    os.path.basename(image_path),
                    data.get('surname', ''),
                    data.get('name', ''),
                    data.get('patronymic', ''),
                    data.get('series_number', ''),
                    data.get('issue_date', ''),
                    data.get('birth_date', ''),
                    data.get('birth_place', ''),
                    data.get('issued_by', ''),
                    data.get('department_code', ''),
                    data.get('registration_address', ''),
                    data.get('gender', '')
                ]
                writer.writerow(row)
    
    def export_excel(self, file_path: str):
        """Экспорт в Excel"""
        try:
            import pandas as pd
            
            # Подготовка данных
            data_for_df = []
            for image_path, data in self.results.items():
                row = {
                    'Файл': os.path.basename(image_path),
                    'Фамилия': data.get('surname', ''),
                    'Имя': data.get('name', ''),
                    'Отчество': data.get('patronymic', ''),
                    'Серия и номер': data.get('series_number', ''),
                    'Дата выдачи': data.get('issue_date', ''),
                    'Дата рождения': data.get('birth_date', ''),
                    'Место рождения': data.get('birth_place', ''),
                    'Кем выдан': data.get('issued_by', ''),
                    'Код подразделения': data.get('department_code', ''),
                    'Адрес': data.get('registration_address', ''),
                    'Пол': data.get('gender', '')
                }
                data_for_df.append(row)
            
            # Создание DataFrame и сохранение
            df = pd.DataFrame(data_for_df)
            df.to_excel(file_path, index=False, engine='openpyxl')
            
        except ImportError:
            # Fallback к CSV если нет pandas
            csv_path = file_path.replace('.xlsx', '.csv')
            self.export_csv(csv_path)
            raise ImportError("Для экспорта в Excel нужен pandas. Сохранено как CSV.")
    
    def clear_all(self):
        """Очистка всех данных"""
        reply = QMessageBox.question(
            self,
            "Подтверждение",
            "Очистить все загруженные файлы и результаты?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.selected_images.clear()
            self.results.clear()
            
            # Очистка UI
            self.files_list.clear()
            self.files_count_label.setText("Файлов: 0")
            self.results_table.setRowCount(0)
            self.json_view.clear()
            
            # Очистка preview
            for i in reversed(range(self.preview_layout.count())): 
                self.preview_layout.itemAt(i).widget().setParent(None)
            
            # Деактивация кнопок
            self.btn_process.setEnabled(False)
            self.btn_export.setEnabled(False)
            
            # Обновление статуса
            self.status_label.setText("Готов к работе")
            self.status_label.setStyleSheet("color: #28a745; font-weight: bold;")
    
    def closeEvent(self, event):
        """Обработка закрытия приложения"""
        if hasattr(self, 'worker') and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Подтверждение",
                "OCR процесс все еще выполняется. Выйти?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.worker.terminate()
                self.worker.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


class SplashScreen(QWidget):
    """Экран загрузки приложения"""
    def __init__(self):
        super().__init__()
        self.setFixedSize(400, 300)
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        # Центрирование экрана
        self.center()
        
        # Layout
        layout = QVBoxLayout()
        layout.setContentsMargins(30, 30, 30, 30)
        
        # Заголовок
        title = QLabel("🔍 OCR для Паспортов")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setStyleSheet("color: white; margin: 20px;")
        layout.addWidget(title)
        
        # Версия
        version = QLabel("Версия 2.0")
        version.setAlignment(Qt.AlignCenter)
        version.setFont(QFont("Arial", 12))
        version.setStyleSheet("color: #e9ecef; margin-bottom: 20px;")
        layout.addWidget(version)
        
        # Прогресс бар
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setStyleSheet("""
            QProgressBar {
                border: 2px solid white;
                border-radius: 10px;
                text-align: center;
                color: white;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 8px;
            }
        """)
        layout.addWidget(self.progress)
        
        # Статус
        self.status = QLabel("Инициализация...")
        self.status.setAlignment(Qt.AlignCenter)
        self.status.setStyleSheet("color: white; margin-top: 10px;")
        layout.addWidget(self.status)
        
        layout.addStretch()
        self.setLayout(layout)
        
        # Таймер для анимации загрузки
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_progress)
        self.progress_value = 0
        
    def center(self):
        """Центрирование окна"""
        screen = QApplication.desktop().screenGeometry()
        size = self.geometry()
        self.move(
            (screen.width() - size.width()) // 2,
            (screen.height() - size.height()) // 2
        )
    
    def paintEvent(self, event):
        """Отрисовка фона"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Градиентный фон
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0, QColor(102, 126, 234))
        gradient.setColorAt(1, QColor(118, 75, 162))
        
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(self.rect(), 15, 15)
    
    def start_loading(self):
        """Запуск анимации загрузки"""
        self.timer.start(50)
    
    def update_progress(self):
        """Обновление прогресса"""
        self.progress_value += 2
        self.progress.setValue(self.progress_value)
        
        # Статусы загрузки
        if self.progress_value < 30:
            self.status.setText("Загрузка библиотек...")
        elif self.progress_value < 60:
            self.status.setText("Инициализация OCR...")
        elif self.progress_value < 90:
            self.status.setText("Подготовка интерфейса...")
        else:
            self.status.setText("Запуск приложения...")
        
        if self.progress_value >= 100:
            self.timer.stop()
            self.close()


def main():
    """Главная функция запуска приложения"""
    app = QApplication(sys.argv)
    app.setApplicationName("OCR для Российских Паспортов")
    app.setApplicationVersion("2.0")
    
    # Установка иконки приложения (если есть)
    # app.setWindowIcon(QIcon("icon.png"))
    
    # Показ экрана загрузки
    splash = SplashScreen()
    splash.show()
    splash.start_loading()
    
    # Обработка событий во время загрузки
    def show_main_window():
        splash.close()
        window = PassportOCRGUI()
        window.show()
        return window
    
    # Запуск главного окна через 3 секунды
    QTimer.singleShot(3000, lambda: show_main_window())
    
    # Обработка событий
    app.processEvents()
    
    # Главное окно
    window = show_main_window()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()