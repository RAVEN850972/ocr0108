#!/usr/bin/env python3
"""
Скрипт запуска GUI приложения OCR для паспортов
Проверяет зависимости и запускает приложение
"""
import sys
import subprocess
import importlib.util

def check_dependencies():
    """Проверка установленных зависимостей"""
    required_packages = [
        ('cv2', 'opencv-python'),
        ('easyocr', 'easyocr'), 
        ('numpy', 'numpy'),
        ('PyQt5', 'PyQt5'),
        ('PIL', 'Pillow')
    ]
    
    missing_packages = []
    
    print("🔍 Проверка зависимостей...")
    
    for import_name, package_name in required_packages:
        spec = importlib.util.find_spec(import_name)
        if spec is None:
            missing_packages.append(package_name)
            print(f"❌ {package_name} не установлен")
        else:
            print(f"✅ {package_name} найден")
    
    return missing_packages

def install_missing_packages(missing_packages):
    """Установка недостающих пакетов"""
    if not missing_packages:
        return True
    
    print(f"\n📦 Необходимо установить: {', '.join(missing_packages)}")
    
    try:
        user_input = input("Установить автоматически? (y/n): ").lower().strip()
        if user_input in ['y', 'yes', 'да', 'д']:
            print("⏳ Установка пакетов...")
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', 
                '-r', 'requirements_gui.txt'
            ])
            print("✅ Пакеты установлены успешно!")
            return True
        else:
            print("❗ Установите пакеты вручную:")
            print(f"   pip install -r requirements_gui.txt")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка установки: {e}")
        print("💡 Попробуйте установить вручную:")
        print("   pip install -r requirements_gui.txt")
        return False
    except KeyboardInterrupt:
        print("\n❌ Установка отменена пользователем")
        return False

def check_ocr_module():
    """Проверка наличия модуля OCR"""
    try:
        from final_passport_ocr import RussianPassportOCR
        print("✅ Модуль OCR найден")
        return True
    except ImportError:
        print("❌ Модуль final_passport_ocr.py не найден!")
        print("💡 Убедитесь что файл final_passport_ocr.py находится в той же папке")
        return False

def main():
    """Главная функция запуска"""
    print("🚀 ЗАПУСК OCR ПРИЛОЖЕНИЯ ДЛЯ ПАСПОРТОВ")
    print("=" * 50)
    
    # Проверка зависимостей
    missing = check_dependencies()
    
    if missing:
        success = install_missing_packages(missing)
        if not success:
            print("\n❌ Не удалось установить зависимости. Выход.")
            return
    
    # Проверка модуля OCR
    if not check_ocr_module():
        print("\n❌ Критическая ошибка: модуль OCR не найден. Выход.")
        return
    
    print("\n🎉 Все проверки пройдены! Запуск приложения...")
    print("-" * 50)
    
    # Запуск GUI
    try:
        from passport_gui import main as gui_main
        gui_main()
    except Exception as e:
        print(f"❌ Ошибка запуска GUI: {e}")
        print("\n🔧 Отладочная информация:")
        import traceback
        traceback.print_exc()
        
        print("\n💡 Попробуйте:")
        print("   1. Переустановить зависимости: pip install -r requirements_gui.txt")
        print("   2. Проверить версию Python (требуется 3.7+)")
        print("   3. Запустить напрямую: python passport_gui.py")

if __name__ == "__main__":
    main()