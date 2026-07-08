import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk


class Processor:
    def __init__(self):
        self.img = None
        self.processed_roi = None

    def load_image(self, filepath):
        self.img = cv2.imread(filepath)
        return self.img is not None

    def validate_coordinates(self, x, y, w, h):
        if self.img is None:
            return False

        height, width = self.img.shape[:2]

        if x < 0 or y < 0 or w <= 0 or h <= 0:
            return False

        if x + w > width or y + h > height:
            return False

        return True

    def process_roi(self, x, y, w, h, blue_enhancement):
        roi = self.img[y:y + h, x:x + w]

        b, g, r = cv2.split(roi)

        enhancement_matrix = np.full(b.shape, blue_enhancement, dtype=np.uint8)

        b = cv2.add(b, enhancement_matrix)

        self.processed_roi = cv2.merge((b, g, r))
        return self.processed_roi

    def save_result(self, filepath):
        if self.processed_roi is not None:
            cv2.imwrite(filepath, self.processed_roi)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Обработка изображений (OpenCV + Tkinter)")
        self.geometry("800x600")

        self.processor = Processor()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_main = ttk.Frame(self.notebook)
        self.tab_process = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_main, text="Исходное изображение")
        self.notebook.add(self.tab_process, text="Обработка ROI")

        self.setup_main_tab()
        self.setup_process_tab()

    def setup_main_tab(self):
        btn_frame = ttk.Frame(self.tab_main)
        btn_frame.pack(pady=10)

        self.btn_load = ttk.Button(btn_frame, text="Загрузить картинку", command=self.load_image_ui)
        self.btn_load.pack()

        self.lbl_original_img = tk.Label(self.tab_main, text="Здесь будет исходное изображение")
        self.lbl_original_img.pack(expand=True)

    def setup_process_tab(self):
        controls_frame = ttk.LabelFrame(self.tab_process, text="Настройки области и каналов")
        controls_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(controls_frame, text="X:").grid(row=0, column=0, padx=5, pady=5)
        self.entry_x = ttk.Entry(controls_frame, width=10)
        self.entry_x.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(controls_frame, text="Y:").grid(row=0, column=2, padx=5, pady=5)
        self.entry_y = ttk.Entry(controls_frame, width=10)
        self.entry_y.grid(row=0, column=3, padx=5, pady=5)

        ttk.Label(controls_frame, text="W (Ширина):").grid(row=1, column=0, padx=5, pady=5)
        self.entry_w = ttk.Entry(controls_frame, width=10)
        self.entry_w.grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(controls_frame, text="H (Высота):").grid(row=1, column=2, padx=5, pady=5)
        self.entry_h = ttk.Entry(controls_frame, width=10)
        self.entry_h.grid(row=1, column=3, padx=5, pady=5)

        self.entry_x.insert(0, "50")
        self.entry_y.insert(0, "50")
        self.entry_w.insert(0, "200")
        self.entry_h.insert(0, "200")

        ttk.Label(controls_frame, text="Усиление B (Blue):").grid(row=0, column=4, rowspan=2, padx=15)
        self.scale_blue = tk.Scale(controls_frame, from_=0, to=100, orient=tk.HORIZONTAL)
        self.scale_blue.grid(row=0, column=5, rowspan=2, padx=5)

        btn_frame = ttk.Frame(self.tab_process)
        btn_frame.pack(pady=5)

        self.btn_process = ttk.Button(btn_frame, text="Обработать фрагмент", command=self.process_image_ui)
        self.btn_process.pack(side=tk.LEFT, padx=10)

        self.btn_save = ttk.Button(btn_frame, text="Сохранить результат", command=self.save_image_ui, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT, padx=10)

        self.lbl_processed_img = tk.Label(self.tab_process, text="Здесь будет обработанный фрагмент")
        self.lbl_processed_img.pack(expand=True)

    def load_image_ui(self):
        filepath = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if filepath:
            if self.processor.load_image(filepath):
                self.show_cv_image(self.processor.img, self.lbl_original_img, max_size=(700, 450))
                messagebox.showinfo("Успех", f"Изображение загружено.\nРазмер: {self.processor.img.shape}")
            else:
                messagebox.showerror("Ошибка", "Не удалось загрузить изображение.")

    def process_image_ui(self):
        if self.processor.img is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение!")
            return

        try:
            x = int(self.entry_x.get())
            y = int(self.entry_y.get())
            w = int(self.entry_w.get())
            h = int(self.entry_h.get())
            blue_val = int(self.scale_blue.get())

            if not self.processor.validate_coordinates(x, y, w, h):
                messagebox.showerror(
                    "Ошибка координат",
                    f"Координаты выходят за пределы изображения!\nДоступный размер: {self.processor.img.shape[:2][1]}x{self.processor.img.shape[:2][0]}"
                )
                return

            processed_roi = self.processor.process_roi(x, y, w, h, blue_val)

            self.show_cv_image(processed_roi, self.lbl_processed_img, max_size=(500, 400))

            self.btn_save.config(state=tk.NORMAL)

        except ValueError:
            messagebox.showerror("Ошибка ввода", "Координаты должны быть целыми числами!")

    def save_image_ui(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("BMP", "*.bmp")]
        )
        if filepath:
            self.processor.save_result(filepath)
            messagebox.showinfo("Успех", "Изображение успешно сохранено!")

    def show_cv_image(self, cv_img, label_widget, max_size=(600, 600)):
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb_img)

        pil_img.thumbnail(max_size, Image.Resampling.LANCZOS)

        img_tk = ImageTk.PhotoImage(image=pil_img)

        label_widget.config(image=img_tk, text="")
        label_widget.image = img_tk


if __name__ == "__main__":
    app = App()
    app.mainloop()