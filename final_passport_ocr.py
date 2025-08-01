#!/usr/bin/env python3
"""
Универсальная финальная версия OCR для российских паспортов
Работает с любыми паспортами, не привязана к конкретным примерам
"""
import cv2
import numpy as np
import easyocr
import re
from typing import Dict, List, Tuple, Optional
import json
import math
from collections import Counter

class UniversalImagePreprocessor:
    """Универсальная предобработка изображений паспортов"""
    
    def preprocess_passport_image(self, image: np.ndarray) -> List[np.ndarray]:
        """Создание множественных версий изображения для лучшего распознавания"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        processed_images = []
        
        # 1. Оригинальное изображение с базовым улучшением
        enhanced = self._basic_enhancement(gray)
        processed_images.append(enhanced)
        
        # 2. Коррекция наклона
        deskewed = self._deskew_image(gray)
        if deskewed is not None:
            processed_images.append(self._basic_enhancement(deskewed))
        
        # 3. Высококонтрастная версия
        high_contrast = self._high_contrast_version(gray)
        processed_images.append(high_contrast)
        
        # 4. Бинарная версия
        binary = self._binary_version(gray)
        processed_images.append(binary)
        
        # 5. Версия с шумоподавлением
        denoised = self._denoise_version(gray)
        processed_images.append(denoised)
        
        return processed_images
    
    def _basic_enhancement(self, image: np.ndarray) -> np.ndarray:
        """Базовое улучшение качества изображения"""
        # CLAHE для улучшения контраста
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(image)
        
        # Легкое размытие для сглаживания
        blurred = cv2.GaussianBlur(enhanced, (3,3), 0)
        
        # Повышение резкости
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(blurred, -1, kernel)
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    def _deskew_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Автоматическая коррекция наклона документа"""
        try:
            # Поиск краев для определения наклона
            edges = cv2.Canny(image, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None:
                angles = []
                for rho, theta in lines[:10]:  # Берем первые 10 линий
                    angle = theta * 180 / np.pi - 90
                    angles.append(angle)
                
                if angles:
                    # Медианный угол наклона
                    median_angle = np.median(angles)
                    
                    if abs(median_angle) > 0.5:  # Корректируем только значительные наклоны
                        (h, w) = image.shape[:2]
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                        rotated = cv2.warpAffine(image, M, (w, h), 
                                               flags=cv2.INTER_CUBIC, 
                                               borderMode=cv2.BORDER_REPLICATE)
                        return rotated
            
            return image
        except Exception:
            return None
    
    def _high_contrast_version(self, image: np.ndarray) -> np.ndarray:
        """Высококонтрастная версия для слабого текста"""
        # Увеличиваем контраст
        contrasted = cv2.convertScaleAbs(image, alpha=1.8, beta=30)
        
        # CLAHE с высокими параметрами
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
        enhanced = clahe.apply(contrasted)
        
        return enhanced
    
    def _binary_version(self, image: np.ndarray) -> np.ndarray:
        """Бинарная версия изображения"""
        # Адаптивная бинаризация
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Проверяем инверсию
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
        
        return binary
    
    def _denoise_version(self, image: np.ndarray) -> np.ndarray:
        """Версия с шумоподавлением"""
        # Медианный фильтр
        denoised = cv2.medianBlur(image, 3)
        
        # Морфологическая очистка
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        
        return cleaned


class UniversalTextCorrector:
    """Универсальный корректор текста для OCR"""
    
    def __init__(self):
        # Универсальные замены символов (не привязаны к конкретным примерам)
        self.char_corrections = {
            # Цифры часто путаются с буквами
            'О': '0', 'о': '0', 'Q': '0', 'D': '0',
            'I': '1', 'l': '1', '|': '1', 'i': '1',
            'В': '8', 'в': '8', 'B': '8',
            'б': '6', 'Б': '6', 'G': '6',
            'З': '3', 'з': '3', 'Z': '3',
            'S': '5', 's': '5',
            'Т': '7', 'т': '7', 'T': '7',
            'д': '9', 'g': '9', 'q': '9'
        }
        
        # Универсальные паттерны для мест
        self.location_patterns = [
            (r'(москв)[ае]', r'\1а'),
            (r'(санкт).?(петер).?(бург)', r'\1-\2\3'),
            (r'(ленин).?(град)', r'\1\2'),
            (r'(калинин).?(град)', r'\1\2'),
            (r'(архан).?(гельск)', r'\1\2'),
            (r'(екатерин).?(бург)', r'\1\2'),
            (r'(нижн).?(новгород)', r'\1ий \2'),
            (r'(ростов).?(дон)', r'\1-на-\2у')
        ]
        
        # Универсальные паттерны для ведомств
        self.agency_patterns = [
            (r'отдел.*?(внутр.*?дел)', 'ОТДЕЛОМ ВНУТРЕННИХ ДЕЛ'),
            (r'уфмс.*?росси', 'УФМС РОССИИ'),
            (r'гувм.*?мвд', 'ГУВМ МВД РОССИИ'),
            (r'мвд.*?росси', 'МВД РОССИИ')
        ]
    
    def correct_text_universal(self, text: str, context: str = 'general') -> str:
        """Универсальная коррекция текста"""
        if not text:
            return text
        
        corrected = text.strip()
        
        # Базовая очистка
        corrected = re.sub(r'\s+', ' ', corrected)
        
        # Применяем универсальные замены символов
        if context in ['number', 'code', 'date']:
            # Для номеров, кодов и дат - заменяем буквы на цифры
            for char, digit in self.char_corrections.items():
                corrected = corrected.replace(char, digit)
        elif context == 'location':
            # Для мест - применяем паттерны
            for pattern, replacement in self.location_patterns:
                corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
        elif context == 'agency':
            # Для ведомств
            for pattern, replacement in self.agency_patterns:
                if re.search(pattern, corrected, flags=re.IGNORECASE):
                    corrected = replacement
                    break
        
        return corrected


class UniversalFieldExtractor:
    """Универсальный экстрактор полей паспорта"""
    
    def __init__(self):
        self.corrector = UniversalTextCorrector()
        
        # Все возможные серии паспортов РФ (по регионам)
        self.valid_series_ranges = {
            range(1, 100): 'Различные регионы РФ'
        }
    
    def extract_department_code(self, texts: List[str]) -> str:
        """Универсальное извлечение кода подразделения"""
        full_text = ' '.join(texts)
        
        # Исправляем символы для кодов
        corrected_text = self.corrector.correct_text_universal(full_text, 'code')
        
        # Паттерны для кодов подразделений
        patterns = [
            r'\b(\d{3})\s*[-–—]\s*(\d{3})\b',  # XXX-XXX
            r'\b(\d{3})[-–—](\d{3})\b',        # XXX-XXX слитно
            r'\b(\d{6})\b',                    # XXXXXX
            r'(\d{3})\s+(\d{3})'              # XXX XXX
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, corrected_text)
            for match in matches:
                if isinstance(match, tuple) and len(match) == 2:
                    code1, code2 = match
                    if self._validate_department_code(code1, code2):
                        return f"{code1}-{code2}"
                elif isinstance(match, str) and len(match) == 6:
                    if self._validate_department_code(match[:3], match[3:]):
                        return f"{match[:3]}-{match[3:]}"
        
        return ""
    
    def _validate_department_code(self, code1: str, code2: str) -> bool:
        """Валидация кода подразделения"""
        try:
            num1, num2 = int(code1), int(code2)
            # Коды подразделений: первая часть 100-999, вторая 000-999
            return 100 <= num1 <= 999 and 0 <= num2 <= 999
        except ValueError:
            return False
    
    def extract_dates(self, texts: List[str]) -> Dict[str, str]:
        """Универсальное извлечение дат"""
        dates_data = {'birth_date': '', 'issue_date': ''}
        
        # Исправляем символы для дат
        corrected_texts = [self.corrector.correct_text_universal(text, 'date') for text in texts]
        full_text = ' '.join(corrected_texts)
        
        # Паттерны для дат
        date_patterns = [
            r'\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b',
            r'\b(\d{1,2})\.(\d{1,2})\.(\d{2})\b',
            r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b',
            r'(\d{2})\.(\d{2})\s+(\d{4})',
            r'(\d{1,2})\s+(\d{1,2})\s+(\d{4})'
        ]
        
        found_dates = []
        
        for text in corrected_texts + [full_text]:
            for pattern in date_patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    date_str = self._process_date_match(match)
                    if date_str:
                        year = int(date_str.split('.')[2])
                        found_dates.append((date_str, year))
        
        # Удаляем дубликаты и сортируем
        unique_dates = list(set(found_dates))
        unique_dates.sort(key=lambda x: x[1])
        
        # Логика присвоения дат
        if len(unique_dates) == 1:
            date_str, year = unique_dates[0]
            if year >= 1997:  # Паспорта нового образца с 1997 года
                dates_data['issue_date'] = date_str
            else:
                dates_data['birth_date'] = date_str
        elif len(unique_dates) >= 2:
            dates_data['birth_date'] = unique_dates[0][0]
            dates_data['issue_date'] = unique_dates[-1][0]
        
        return dates_data
    
    def _process_date_match(self, match: Tuple[str, str, str]) -> Optional[str]:
        """Обработка найденного совпадения даты"""
        try:
            day, month, year = match
            
            # Конвертация 2-значного года
            if len(year) == 2:
                year_int = int(year)
                # Правило: если > 30, то 19XX, иначе 20XX
                year = f"19{year}" if year_int > 30 else f"20{year}"
            
            # Валидация
            day_int, month_int, year_int = int(day), int(month), int(year)
            if (1 <= day_int <= 31 and 1 <= month_int <= 12 and 
                1900 <= year_int <= 2030):
                return f"{day.zfill(2)}.{month.zfill(2)}.{year}"
        except (ValueError, IndexError):
            pass
        
        return None
    
    def extract_series_number(self, texts: List[str]) -> str:
        """Универсальное извлечение серии и номера паспорта"""
        full_text = ' '.join(texts)
        
        # Исправляем символы для номеров
        corrected_text = self.corrector.correct_text_universal(full_text, 'number')
        
        # Паттерны для серии и номера
        patterns = [
            r'\b(\d{2})\s*(\d{2})\s+(\d{6})\b',  # XX XX XXXXXX
            r'\b(\d{4})\s+(\d{6})\b',            # XXXX XXXXXX
            r'\b(\d{2})(\d{2})(\d{6})\b',        # XXXXXXXXXX слитно
            r'\b(\d{10})\b'                      # 10 цифр подряд
        ]
        
        for pattern in patterns:
            match = re.search(pattern, corrected_text)
            if match:
                result = self._format_series_number(match.groups())
                if result and self._validate_series_number(result):
                    return result
        
        # Поиск отдельных компонентов
        return self._find_separated_series_number(texts)
    
    def _format_series_number(self, groups: Tuple) -> Optional[str]:
        """Форматирование серии и номера"""
        if len(groups) == 3:
            if len(groups[0]) == 2:  # XX XX XXXXXX
                return f"{groups[0]} {groups[1]} {groups[2]}"
            else:  # XXXX XXXXXX
                series = groups[0]
                return f"{series[:2]} {series[2:]} {groups[1]}"
        elif len(groups) == 2:  # XXXX XXXXXX
            return f"{groups[0][:2]} {groups[0][2:]} {groups[1]}"
        elif len(groups) == 1 and len(groups[0]) == 10:  # 10 цифр подряд
            num = groups[0]
            return f"{num[:2]} {num[2:4]} {num[4:]}"
        
        return None
    
    def _validate_series_number(self, series_number: str) -> bool:
        """Валидация серии и номера паспорта"""
        parts = series_number.split()
        if len(parts) != 3:
            return False
        
        try:
            series1, series2, number = parts
            
            # Проверка формата
            if (len(series1) == 2 and len(series2) == 2 and len(number) == 6 and
                series1.isdigit() and series2.isdigit() and number.isdigit()):
                
                # Проверка диапазонов серии
                series_code = int(series1)
                return 1 <= series_code <= 99
                
        except (ValueError, IndexError):
            pass
        
        return False
    
    def _find_separated_series_number(self, texts: List[str]) -> str:
        """Поиск разделенных компонентов серии и номера"""
        all_numbers = []
        
        for text in texts:
            corrected_text = self.corrector.correct_text_universal(text, 'number')
            numbers = re.findall(r'\d+', corrected_text)
            all_numbers.extend(numbers)
        
        # Группируем по длине
        two_digit = [n for n in all_numbers if len(n) == 2]
        four_digit = [n for n in all_numbers if len(n) == 4]
        six_digit = [n for n in all_numbers if len(n) == 6]
        
        # Различные комбинации
        if four_digit and six_digit:
            # XXXX + XXXXXX
            series = four_digit[0]
            number = six_digit[0]
            result = f"{series[:2]} {series[2:]} {number}"
            if self._validate_series_number(result):
                return result
        
        if len(two_digit) >= 2 and six_digit:
            # XX + XX + XXXXXX
            result = f"{two_digit[0]} {two_digit[1]} {six_digit[0]}"
            if self._validate_series_number(result):
                return result
        
        return ""
    
    def extract_names(self, texts: List[str], confidences: List[float]) -> Dict[str, str]:
        """Универсальное извлечение ФИО"""
        names_data = {'surname': '', 'name': '', 'patronymic': ''}
        
        # Исключения - служебные слова
        exclude_words = {
            'РОССИЙСКАЯ', 'ФЕДЕРАЦИЯ', 'ОТДЕЛОМ', 'ВНУТРЕННИХ', 'ДЕЛ',
            'ОБЛАСТИ', 'ГОРОДА', 'РАЙОН', 'ПАСПОРТ', 'ВЫДАН', 'ОБРАЗЕЦ',
            'НЕСЕТ', 'ЮРИДИЧЕСКОЙ', 'СИЛЫ', 'ГРАЖДАНИН', 'ГРАЖДАНКА',
            'УФМС', 'РОССИИ', 'ГУВМ', 'МВД', 'ДОКУМЕНТ', 'МЕСТО',
            'ЖИТЕЛЬСТВА', 'ЗАРЕГИСТРИРОВАН', 'КОД', 'ПОДРАЗДЕЛЕНИЯ',
            'ДАТА', 'РОЖДЕНИЯ', 'ВЫДАЧИ', 'СЕРИЯ', 'НОМЕР'
        }
        
        # Фильтруем тексты с хорошей доверительностью
        high_conf_texts = [text for text, conf in zip(texts, confidences) if conf > 0.5]
        
        # Паттерн для русских имен
        name_pattern = r'\b[А-ЯЁ][а-яё]{2,25}\b'
        
        potential_names = []
        
        for text in high_conf_texts:
            # Очищаем текст
            clean_text = re.sub(r'[^\w\s]', ' ', text)
            names_in_text = re.findall(name_pattern, clean_text)
            
            for name in names_in_text:
                name_upper = name.upper()
                if name_upper not in exclude_words and len(name) >= 3:
                    # Классифицируем имя по типичным окончаниям
                    name_type = self._classify_name_type(name_upper)
                    if name_type:
                        potential_names.append((name, name_type))
        
        # Присваиваем имена по типам
        for name, name_type in potential_names:
            if name_type == 'surname' and not names_data['surname']:
                names_data['surname'] = name.title()
            elif name_type == 'name' and not names_data['name']:
                names_data['name'] = name.title()
            elif name_type == 'patronymic' and not names_data['patronymic']:
                names_data['patronymic'] = name.title()
        
        return names_data
    
    def _classify_name_type(self, name: str) -> Optional[str]:
        """Классификация типа имени по окончаниям"""
        # Отчества
        if name.endswith(('ОВИЧ', 'ЕВИЧ', 'ИЧ', 'ЬЕВИЧ', 'ЕЕВИЧ', 'ОВНА', 'ЕВНА', 'ИНИЧНА')):
            return 'patronymic'
        
        # Фамилии
        elif name.endswith(('ОВ', 'ЕВ', 'ИН', 'ЫН', 'СКИЙ', 'ЦКИЙ', 'КИЙ', 'ОВА', 'ЕВА', 'ИНА', 'ЫНА', 'СКАЯ', 'ЦКАЯ', 'КАЯ')):
            return 'surname'
        
        # Имена (обычно короче и без характерных окончаний)
        elif 3 <= len(name) <= 15 and not name.endswith(('ОВ', 'ЕВ', 'ИН')):
            return 'name'
        
        return None
    
    def extract_places(self, texts: List[str]) -> Dict[str, str]:
        """Универсальное извлечение мест"""
        places_data = {'birth_place': '', 'registration_address': ''}
        
        # Индикаторы мест рождения
        birth_indicators = ['област', 'край', 'республик', 'город', 'гор.', 'пос.', 'село', 'дер.']
        
        # Индикаторы адреса регистрации
        registration_indicators = ['зарегистрирован', 'регистр', 'проживает', 'адрес']
        
        for text in texts:
            text_lower = text.lower()
            corrected_text = self.corrector.correct_text_universal(text, 'location')
            
            # Проверяем индикаторы места рождения
            if any(indicator in text_lower for indicator in birth_indicators):
                if len(corrected_text) > 5 and not places_data['birth_place']:
                    places_data['birth_place'] = corrected_text.title()
            
            # Проверяем индикаторы регистрации
            elif any(indicator in text_lower for indicator in registration_indicators):
                if len(text) > 8 and not places_data['registration_address']:
                    places_data['registration_address'] = text
        
        return places_data
    
    def extract_issuing_agency(self, texts: List[str]) -> str:
        """Универсальное извлечение органа выдачи"""
        for text in texts:
            corrected_agency = self.corrector.correct_text_universal(text, 'agency')
            if corrected_agency in ['ОТДЕЛОМ ВНУТРЕННИХ ДЕЛ', 'УФМС РОССИИ', 'ГУВМ МВД РОССИИ', 'МВД РОССИИ']:
                return corrected_agency
        
        return ""
    
    def extract_gender(self, texts: List[str]) -> str:
        """Универсальное извлечение пола"""
        full_text = ' '.join(texts).upper()
        
        if re.search(r'\bМУЖ\b', full_text):
            return 'М'
        elif re.search(r'\bЖЕН\b', full_text):
            return 'Ж'
        
        return ""


class RussianPassportOCR:
    """Универсальный класс OCR для российских паспортов"""
    
    def __init__(self):
        """Инициализация OCR"""
        self.reader = easyocr.Reader(['ru', 'en'], gpu=False)
        self.preprocessor = UniversalImagePreprocessor()
        self.extractor = UniversalFieldExtractor()
    
    def extract_text_robust(self, image: np.ndarray) -> List[Tuple[str, float, Tuple]]:
        """Надежное извлечение текста с множественными настройками"""
        all_results = []
        
        # Настройки для разных типов контента
        settings_list = [
            # Стандартные настройки
            {'width_ths': 0.7, 'height_ths': 0.7, 'contrast_ths': 0.1, 'adjust_contrast': 0.5},
            # Для мелкого текста
            {'width_ths': 0.5, 'height_ths': 0.5, 'contrast_ths': 0.05, 'adjust_contrast': 0.8},
            # Для низкого контраста
            {'width_ths': 0.8, 'height_ths': 0.8, 'contrast_ths': 0.01, 'adjust_contrast': 1.0}
        ]
        
        for settings in settings_list:
            try:
                results = self.reader.readtext(
                    image, detail=1, paragraph=False, **settings
                )
                
                for result in results:
                    if len(result) == 3:
                        bbox, text, conf = result
                        if conf > 0.05 and len(text.strip()) > 0:
                            x1, y1 = bbox[0]
                            x2, y2 = bbox[2]
                            bbox_info = (int(x1), int(y1), int(x2-x1), int(y2-y1))
                            all_results.append((text.strip(), conf, bbox_info))
                            
            except Exception as e:
                print(f"Ошибка настройки OCR: {e}")
        
        # Объединяем схожие результаты
        return self._merge_similar_results(all_results)
    
    def _merge_similar_results(self, results: List[Tuple[str, float, Tuple]]) -> List[Tuple[str, float, Tuple]]:
        """Объединение схожих результатов"""
        if not results:
            return []
        
        grouped = {}
        tolerance = 30
        
        for text, conf, bbox in results:
            x, y, w, h = bbox
            center = (x + w//2, y + h//2)
            
            # Поиск существующей группы
            found_group = None
            for group_center in grouped.keys():
                if (abs(center[0] - group_center[0]) < tolerance and 
                    abs(center[1] - group_center[1]) < tolerance):
                    found_group = group_center
                    break
            
            if found_group:
                grouped[found_group].append((text, conf, bbox))
            else:
                grouped[center] = [(text, conf, bbox)]
        
        # Выбираем лучший результат из каждой группы
        merged = []
        for group in grouped.values():
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Выбираем с максимальной доверительностью
                best = max(group, key=lambda x: x[1])
                merged.append(best)
        
        return merged
    
    def process_passport_image(self, image_path: str, debug: bool = True) -> Dict[str, str]:
        """Универсальная обработка изображения паспорта"""
        try:
            # Загрузка изображения
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Не удалось загрузить изображение: {image_path}")
            
            if debug:
                print(f"📸 Обработка изображения: {image_path}")
                print(f"Размер изображения: {image.shape}")
            
            # Предобработка - создание множественных версий
            processed_images = self.preprocessor.preprocess_passport_image(image)
            
            # Извлечение текста со всех версий
            all_text_results = []
            
            for i, processed_img in enumerate(processed_images):
                if debug:
                    print(f"🔍 Обработка версии {i+1}/{len(processed_images)}")
                
                text_results = self.extract_text_robust(processed_img)
                all_text_results.extend(text_results)
            
            # Объединение и дедупликация результатов
            merged_results = self._merge_similar_results(all_text_results)
            
            if debug:
                print(f"🔍 Найдено уникальных текстовых элементов: {len(merged_results)}")
                print("Извлеченные тексты:")
                for i, (text, conf, bbox) in enumerate(merged_results[:25]):
                    print(f"  {i+1:2d}. {text} (доверие: {conf:.2f})")
            
            # Извлечение данных
            texts = [result[0] for result in merged_results]
            confidences = [result[1] for result in merged_results]
            
            if debug:
                full_text = ' '.join(texts)
                print(f"Весь распознанный текст: {full_text}")
            
            # Извлечение полей паспорта
            passport_data = self._extract_all_fields(texts, confidences)
            
            return passport_data
            
        except Exception as e:
            print(f"❌ Ошибка при обработке {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _extract_all_fields(self, texts: List[str], confidences: List[float]) -> Dict[str, str]:
        """Извлечение всех полей паспорта"""
        data = {
            'surname': '', 'name': '', 'patronymic': '',
            'series_number': '', 'issued_by': '', 'issue_date': '',
            'birth_date': '', 'birth_place': '', 'department_code': '',
            'registration_address': '', 'gender': ''
        }
        
        # Извлекаем каждое поле универсальными методами
        
        # 1. Код подразделения
        data['department_code'] = self.extractor.extract_department_code(texts)
        
        # 2. Даты
        dates = self.extractor.extract_dates(texts)
        data.update(dates)
        
        # 3. Серия и номер
        data['series_number'] = self.extractor.extract_series_number(texts)
        
        # 4. ФИО
        names = self.extractor.extract_names(texts, confidences)
        data.update(names)
        
        # 5. Места
        places = self.extractor.extract_places(texts)
        data.update(places)
        
        # 6. Орган выдачи
        data['issued_by'] = self.extractor.extract_issuing_agency(texts)
        
        # 7. Пол
        data['gender'] = self.extractor.extract_gender(texts)
        
        return data
    
    def save_results(self, results: Dict[str, Dict], output_file: str = "universal_passport_results.json"):
        """Сохранение результатов в JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"💾 Результаты сохранены в {output_file}")


def main():
    """Основная функция для тестирования универсального OCR"""
    ocr = UniversalRussianPassportOCR()
    
    test_images = [
        'passport1.jpg', 'passport2.jpg', 'passport3.jpg',
        'passport4.jpg', 'pas1.jpg', 'pas2.jpg'
    ]
    
    results = {}
    
    print("🚀 ЗАПУСК УНИВЕРСАЛЬНОГО OCR ДЛЯ РОССИЙСКИХ ПАСПОРТОВ")
    print("🌐 Работает с любыми паспортами РФ")
    print("=" * 70)
    
    for img_path in test_images:
        try:
            result = ocr.process_passport_image(img_path, debug=True)
            results[img_path] = result
            
            print(f"\n📋 Результат для {img_path}:")
            print("-" * 40)
            
            field_names = {
                'surname': 'Фамилия', 'name': 'Имя', 'patronymic': 'Отчество',
                'series_number': 'Серия и номер', 'issued_by': 'Кем выдан',
                'issue_date': 'Дата выдачи', 'birth_date': 'Дата рождения',
                'birth_place': 'Место рождения', 'department_code': 'Код подразделения',
                'registration_address': 'Адрес регистрации', 'gender': 'Пол'
            }
            
            found_fields = 0
            total_fields = len(field_names)
            
            for field, value in result.items():
                if value:
                    print(f"✅ {field_names.get(field, field)}: {value}")
                    found_fields += 1
                else:
                    print(f"❌ {field_names.get(field, field)}: не найдено")
            
            coverage = (found_fields / total_fields) * 100
            print(f"\n📊 Покрытие полей: {found_fields}/{total_fields} ({coverage:.1f}%)")
            
            if found_fields == 0:
                print("⚠️  Данные не извлечены - возможно проблема с качеством изображения")
                
        except FileNotFoundError:
            print(f"⚠️  Файл {img_path} не найден")
        except Exception as e:
            print(f"❌ Ошибка при обработке {img_path}: {e}")
    
    # Сохранение результатов
    if results:
        ocr.save_results(results)
        
        # Статистика по всем файлам
        print(f"\n{'='*70}")
        print("📊 ОБЩАЯ СТАТИСТИКА:")
        
        total_files = len(results)
        field_stats = {}
        
        for file_result in results.values():
            for field, value in file_result.items():
                if field not in field_stats:
                    field_stats[field] = 0
                if value:
                    field_stats[field] += 1
        
        print(f"Обработано файлов: {total_files}")
        print("Успешность извлечения полей:")
        
        field_names = {
            'surname': 'Фамилии', 'name': 'Имена', 'patronymic': 'Отчества',
            'series_number': 'Серии и номера', 'issued_by': 'Органы выдачи',
            'issue_date': 'Даты выдачи', 'birth_date': 'Даты рождения',
            'birth_place': 'Места рождения', 'department_code': 'Коды подразделений',
            'registration_address': 'Адреса', 'gender': 'Пол'
        }
        
        for field, count in field_stats.items():
            percentage = (count / total_files) * 100
            field_name = field_names.get(field, field)
            print(f"  {field_name}: {count}/{total_files} ({percentage:.1f}%)")
    
    print(f"\n{'='*70}")
    print("✅ Обработка завершена!")


# Дополнительные утилиты для работы с паспортными данными
class PassportDataValidator:
    """Валидатор паспортных данных"""
    
    @staticmethod
    def validate_passport_data(data: Dict[str, str]) -> Dict[str, bool]:
        """Валидация извлеченных данных паспорта"""
        validation_results = {}
        
        # Валидация серии и номера
        series_number = data.get('series_number', '')
        validation_results['series_number_valid'] = PassportDataValidator._validate_series_number(series_number)
        
        # Валидация дат
        birth_date = data.get('birth_date', '')
        issue_date = data.get('issue_date', '')
        validation_results['birth_date_valid'] = PassportDataValidator._validate_date(birth_date)
        validation_results['issue_date_valid'] = PassportDataValidator._validate_date(issue_date)
        validation_results['dates_logical'] = PassportDataValidator._validate_dates_logic(birth_date, issue_date)
        
        # Валидация кода подразделения
        dept_code = data.get('department_code', '')
        validation_results['dept_code_valid'] = PassportDataValidator._validate_dept_code(dept_code)
        
        # Валидация имен
        surname = data.get('surname', '')
        name = data.get('name', '')
        patronymic = data.get('patronymic', '')
        validation_results['names_valid'] = PassportDataValidator._validate_names(surname, name, patronymic)
        
        return validation_results
    
    @staticmethod
    def _validate_series_number(series_number: str) -> bool:
        """Валидация серии и номера"""
        if not series_number:
            return False
        
        parts = series_number.split()
        if len(parts) != 3:
            return False
        
        try:
            series1, series2, number = parts
            return (len(series1) == 2 and len(series2) == 2 and len(number) == 6 and
                   series1.isdigit() and series2.isdigit() and number.isdigit() and
                   1 <= int(series1) <= 99)
        except:
            return False
    
    @staticmethod
    def _validate_date(date_str: str) -> bool:
        """Валидация формата даты"""
        if not date_str:
            return False
        
        try:
            import datetime
            datetime.datetime.strptime(date_str, '%d.%m.%Y')
            return True
        except:
            return False
    
    @staticmethod
    def _validate_dates_logic(birth_date: str, issue_date: str) -> bool:
        """Валидация логики дат (выдача после рождения, возраст > 14 лет)"""
        if not birth_date or not issue_date:
            return True  # Не можем проверить без обеих дат
        
        try:
            import datetime
            birth = datetime.datetime.strptime(birth_date, '%d.%m.%Y')
            issue = datetime.datetime.strptime(issue_date, '%d.%m.%Y')
            
            # Паспорт выдается после рождения
            if issue <= birth:
                return False
            
            # Паспорт выдается в 14+ лет
            age_at_issue = (issue - birth).days / 365.25
            return age_at_issue >= 14
            
        except:
            return False
    
    @staticmethod
    def _validate_dept_code(dept_code: str) -> bool:
        """Валидация кода подразделения"""
        if not dept_code:
            return False
        
        pattern = r'^\d{3}-\d{3}'
        return bool(re.match(pattern, dept_code))
    
    @staticmethod
    def _validate_names(surname: str, name: str, patronymic: str) -> bool:
        """Валидация имен"""
        # Проверяем что хотя бы фамилия и имя заполнены
        if not surname or not name:
            return False
        
        # Проверяем что имена содержат только буквы
        name_pattern = r'^[А-ЯЁа-яё\-\s]+'
        
        return (re.match(name_pattern, surname) and 
                re.match(name_pattern, name) and
                (not patronymic or re.match(name_pattern, patronymic)))


def demo_universal_ocr():
    """Демонстрация универсального OCR"""
    print("🎯 ДЕМОНСТРАЦИЯ УНИВЕРСАЛЬНОГО OCR")
    print("Этот OCR работает с любыми российскими паспортами")
    print("=" * 60)
    
    # Создаем экземпляр OCR
    ocr = UniversalRussianPassportOCR()
    validator = PassportDataValidator()
    
    # Список для демонстрации (замените на ваши файлы)
    demo_files = ['passport1.jpg', 'passport2.jpg']
    
    for file_path in demo_files:
        try:
            print(f"\n🔍 Обработка: {file_path}")
            
            # Обработка
            result = ocr.process_passport_image(file_path, debug=False)
            
            # Валидация
            validation = validator.validate_passport_data(result)
            
            print("📋 Извлеченные данные:")
            for field, value in result.items():
                if value:
                    status = "✅" if validation.get(f"{field}_valid", True) else "⚠️"
                    print(f"  {status} {field}: {value}")
            
            print(f"📊 Валидация: {sum(validation.values())}/{len(validation)} проверок пройдено")
            
        except FileNotFoundError:
            print(f"❌ Файл {file_path} не найден")


if __name__ == "__main__":
    main()