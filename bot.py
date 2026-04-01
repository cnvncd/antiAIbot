import os
import logging
import zipfile
from pathlib import Path
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from dotenv import load_dotenv
from video_processor import VideoProcessor

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# Создаем папки для временных файлов
TEMP_DIR = Path("temp")
TEMP_DIR.mkdir(exist_ok=True)

# Инициализируем процессор видео
video_processor = VideoProcessor(noise_strength=0.05)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработчик команды /start"""
    await update.message.reply_text(
        "👋 Привет! Я бот для защиты видео от ИИ.\n\n"
        "Отправь мне видео, и я добавлю к нему adversarial noise, "
        "который затруднит анализ ИИ, но будет незаметен для человека.\n\n"
        "Команды:\n"
        "/start - Показать это сообщение\n"
        "/help - Помощь\n"
        "/settings - Настройки силы шума"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработчик команды /help"""
    await update.message.reply_text(
        "📖 Как использовать:\n\n"
        "1. Отправьте мне видео файл\n"
        "2. Дождитесь обработки\n"
        "3. Получите защищенное видео\n\n"
        "⚠️ Обработка может занять время в зависимости от размера видео.\n\n"
        "Технология: Adversarial noise - невидимые возмущения, "
        "которые сбивают нейросети при сохранении качества для человека."
    )


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработчик видео файлов"""
    input_path = None
    output_path = None
    zip_path = None
    video = None

    try:
        # Получаем информацию о видео
        video = update.message.video

        if not video:
            await update.message.reply_text("❌ Пожалуйста, отправьте видео файл.")
            return

        # Проверяем размер (ограничение Telegram API)
        if video.file_size > 50 * 1024 * 1024:  # 50 MB
            await update.message.reply_text(
                "❌ Видео слишком большое. Максимальный размер: 50 MB"
            )
            return

        await update.message.reply_text("⏳ Загружаю видео...")

        # Скачиваем файл
        file = await context.bot.get_file(video.file_id)
        input_path = TEMP_DIR / f"input_{video.file_id}.mp4"
        output_path = TEMP_DIR / f"output_{video.file_id}.mp4"

        await file.download_to_drive(input_path)

        logger.info(f"Видео загружено: {input_path}")

        await update.message.reply_text(
            "🔄 Обрабатываю видео...\nЭто может занять несколько минут."
        )

        # Обрабатываем видео
        success = video_processor.process_video(str(input_path), str(output_path))

        if not success:
            await update.message.reply_text(
                "❌ Ошибка при обработке видео. Попробуйте другой файл."
            )
            return

        await update.message.reply_text("📤 Отправляю обработанное видео...")

        # Создаем ZIP архив без сжатия (быстрее)
        zip_path = TEMP_DIR / f"protected_{video.file_id}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zipf:
            zipf.write(output_path, f"protected_video.mp4")

        # Удаляем обработанное видео сразу после архивации для экономии памяти
        output_path.unlink(missing_ok=True)

        # Отправляем ZIP файл с увеличенным таймаутом
        with open(zip_path, "rb") as zip_file:
            await update.message.reply_document(
                document=zip_file,
                filename="protected_video.zip",
                caption="✅ Видео защищено от ИИ анализа\n📦 Упаковано в ZIP",
                read_timeout=300,
                write_timeout=300,
                connect_timeout=60,
            )

        # Удаляем временные файлы
        input_path.unlink(missing_ok=True)
        zip_path.unlink(missing_ok=True)

        logger.info(f"Обработка завершена для {video.file_id}")

    except Exception as e:
        logger.error(f"Ошибка при обработке видео: {e}", exc_info=True)
        await update.message.reply_text(f"❌ Произошла ошибка при обработке: {str(e)}")
        # Очищаем временные файлы при ошибке
        try:
            if input_path and input_path.exists():
                input_path.unlink()
            if output_path and output_path.exists():
                output_path.unlink()
            if zip_path and zip_path.exists():
                zip_path.unlink()
        except:
            pass


def main():
    """Запуск бота"""
    # Получаем токен из переменных окружения
    token = os.getenv("TELEGRAM_BOT_TOKEN")

    if not token:
        logger.error("TELEGRAM_BOT_TOKEN не найден в .env файле!")
        return

    # Создаем приложение
    application = Application.builder().token(token).build()

    # Регистрируем обработчики
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.VIDEO, handle_video))

    # Запускаем бота
    logger.info("Бот запущен!")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
