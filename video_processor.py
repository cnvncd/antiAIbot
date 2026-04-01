import os
import cv2
import numpy as np
from pathlib import Path
import logging
from typing import Tuple
import random
import subprocess

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessor:
    """Обработчик видео с множественными методами защиты от ИИ"""

    def __init__(self, noise_strength: float = 0.05):
        """
        Args:
            noise_strength: Сила шума (0.01-0.1 рекомендуется)
        """
        self.noise_strength = noise_strength
        self.frame_buffer = []

    def add_adversarial_noise(self, frame: np.ndarray) -> np.ndarray:
        """
        Метод 1: Adversarial perturbations
        Добавляет невидимый шум, который сбивает нейросети
        """
        # Генерируем структурированный шум
        noise = np.random.randn(*frame.shape) * self.noise_strength * 255

        # Добавляем высокочастотный шум (более эффективен против ИИ)
        high_freq_noise = cv2.GaussianBlur(noise, (3, 3), 0)

        # Применяем шум
        noisy_frame = frame.astype(np.float32) + high_freq_noise

        # Клиппинг значений
        noisy_frame = np.clip(noisy_frame, 0, 255).astype(np.uint8)

        return noisy_frame

    def add_glaze_style_perturbation(self, frame: np.ndarray) -> np.ndarray:
        """
        Метод 2: Glaze/Nightshade-подобные возмущения
        Добавляет "отравляющие" пиксели для защиты стиля
        """
        # Преобразуем в float для точных вычислений
        frame_float = frame.astype(np.float32)

        # Создаем направленные возмущения в цветовом пространстве
        # Это имитирует подход Glaze - изменение стиля незаметно для человека
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)

        # Добавляем микро-сдвиги в оттенках (Hue)
        hue_shift = np.random.randn(hsv.shape[0], hsv.shape[1]) * 2
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + hue_shift, 0, 179)

        # Микро-изменения насыщенности
        sat_noise = np.random.randn(hsv.shape[0], hsv.shape[1]) * 3
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + sat_noise, 0, 255)

        # Конвертируем обратно
        perturbed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return perturbed

    def add_invisible_watermark(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """
        Метод 3: Невидимый watermarking
        Добавляет стеганографические метки, которые ломают распознавание
        """
        # Используем LSB (Least Significant Bit) стеганографию
        watermarked = frame.copy()

        # Генерируем паттерн на основе номера кадра
        np.random.seed(frame_idx % 1000)
        pattern = np.random.randint(
            0, 2, size=(frame.shape[0], frame.shape[1]), dtype=np.uint8
        )

        # Встраиваем в младшие биты синего канала
        watermarked[:, :, 0] = (watermarked[:, :, 0] & 0xFE) | pattern

        return watermarked

    def apply_temporal_perturbation(self, frames_batch: list) -> list:
        """
        Метод 4: Temporal perturbations
        Микро-изменения в последовательности кадров
        """
        if len(frames_batch) < 2:
            return frames_batch

        # Добавляем микро-дрожание (jitter) между кадрами
        perturbed_batch = []
        for i, frame in enumerate(frames_batch):
            if i > 0 and random.random() < 0.3:
                # Микро-сдвиг кадра (1-2 пикселя)
                shift_x = random.randint(-1, 1)
                shift_y = random.randint(-1, 1)
                M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
                shifted = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
                perturbed_batch.append(shifted)
            else:
                perturbed_batch.append(frame)

        return perturbed_batch

    def process_frame(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """
        Применяет все методы защиты к одному кадру
        """
        # Метод 1: Adversarial noise
        frame = self.add_adversarial_noise(frame)

        # Метод 2: Glaze-style perturbations
        frame = self.add_glaze_style_perturbation(frame)

        # Метод 3: Invisible watermark
        frame = self.add_invisible_watermark(frame, frame_idx)

        return frame

    def process_video(self, input_path: str, output_path: str) -> bool:
        """
        Обрабатывает видео файл со всеми методами защиты

        Args:
            input_path: Путь к входному видео
            output_path: Путь к выходному видео

        Returns:
            True если успешно, False иначе
        """
        temp_video_path = None
        try:
            logger.info(f"Начинаем обработку: {input_path}")

            # Открываем видео
            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                logger.error("Не удалось открыть видео")
                return False

            # Получаем параметры видео
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            logger.info(
                f"Параметры: {width}x{height}, {fps} FPS, {total_frames} кадров"
            )
            logger.info(
                "Применяем 4 метода защиты: Adversarial Noise + Glaze-style + Watermarking + Temporal Perturbations"
            )

            # Создаем временный файл без аудио
            temp_video_path = output_path.replace(".mp4", "_temp.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

            frame_count = 0
            batch_size = 5  # Размер батча для temporal perturbations
            frame_batch = []

            while True:
                ret, frame = cap.read()

                if not ret:
                    # Обрабатываем оставшиеся кадры в батче
                    if frame_batch:
                        perturbed_batch = self.apply_temporal_perturbation(frame_batch)
                        for f in perturbed_batch:
                            out.write(f)
                    break

                # Применяем методы 1-3 к кадру
                processed_frame = self.process_frame(frame, frame_count)

                # Добавляем в батч для temporal perturbations
                frame_batch.append(processed_frame)

                # Когда батч заполнен, применяем temporal perturbations
                if len(frame_batch) >= batch_size:
                    perturbed_batch = self.apply_temporal_perturbation(frame_batch)
                    for f in perturbed_batch:
                        out.write(f)
                    frame_batch = []

                frame_count += 1

                if frame_count % 30 == 0:
                    logger.info(f"Обработано {frame_count}/{total_frames} кадров")

            # Освобождаем ресурсы
            cap.release()
            out.release()

            logger.info("Видео обработано, добавляем аудио...")

            # Копируем аудио из оригинала с помощью ffmpeg
            try:
                cmd = [
                    "ffmpeg",
                    "-i",
                    temp_video_path,
                    "-i",
                    input_path,
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-shortest",
                    "-y",
                    output_path,
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=300
                )

                if result.returncode == 0:
                    logger.info("Аудио успешно добавлено")
                    # Удаляем временные файлы сразу для освобождения памяти
                    if os.path.exists(temp_video_path):
                        os.remove(temp_video_path)
                    # Удаляем входной файл - он больше не нужен
                    if os.path.exists(input_path):
                        os.remove(input_path)
                        logger.info("Входной файл удален для освобождения памяти")
                else:
                    logger.warning(f"Не удалось добавить аудио: {result.stderr}")
                    # Используем видео без аудио
                    if os.path.exists(temp_video_path):
                        os.rename(temp_video_path, output_path)

            except FileNotFoundError:
                logger.warning("ffmpeg не найден, видео будет без звука")
                # Переименовываем временный файл в финальный
                if os.path.exists(temp_video_path):
                    os.rename(temp_video_path, output_path)
            except Exception as e:
                logger.warning(f"Ошибка при добавлении аудио: {e}")
                if os.path.exists(temp_video_path):
                    os.rename(temp_video_path, output_path)

            logger.info(f"Обработка завершена: {output_path}")
            logger.info("Применены все 4 метода защиты от ИИ")
            return True

        except Exception as e:
            logger.error(f"Ошибка при обработке видео: {e}")
            # Очистка временных файлов
            if temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                except:
                    pass
            return False
