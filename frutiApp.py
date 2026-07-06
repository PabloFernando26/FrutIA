import cv2
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import numpy as np
from ultralytics import YOLOWorld # O YOLO si usas el best.pt

# --- Configuración del Diseño Moderno ---
ctk.set_appearance_mode("dark") 
ctk.set_default_color_theme("blue") 

class FrutVIA_App:
    def __init__(self, root):
        self.root = root
        self.root.title("FrutVIA - Sistema de Visión Artificial")
        self.root.geometry("950x650") 
        self.root.minsize(800, 500)

        # --- Cargar Modelo ---
        print("Cargando modelo...")
        self.model = YOLOWorld('yolov8s-worldv2.pt') # Cambia a YOLO('best.pt') si quieres usar tu entremiento
        self.clases_pizarra = [
            "red apple", "yellow banana", "orange citrus fruit", 
            "red round tomato", "dark green rough avocado", "yellow bright lemon"
        ]
        self.model.set_classes(self.clases_pizarra)
        
        self.confianza = 0.40

        # --- Variables de Control ---
        self.cap = None
        self.webcam_activa = False
        self.usar_filtro = ctk.BooleanVar(value=False) # Variable para el nuevo filtro

        # --- Interfaz Gráfica (UI) ---
        self.crear_interfaz()

    def crear_interfaz(self):
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        # ================= PANEL LATERAL =================
        self.frame_menu = ctk.CTkFrame(self.root, width=250, corner_radius=0)
        self.frame_menu.grid(row=0, column=0, sticky="nsew")
        self.frame_menu.grid_rowconfigure(8, weight=1) 

        self.lbl_titulo = ctk.CTkLabel(self.frame_menu, text="🍎 FrutVIA", font=ctk.CTkFont(size=26, weight="bold"))
        self.lbl_titulo.grid(row=0, column=0, padx=20, pady=(30, 10))

        # --- Control de Confianza ---
        self.lbl_slider = ctk.CTkLabel(self.frame_menu, text=f"Sensibilidad: {int(self.confianza*100)}%", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_slider.grid(row=1, column=0, padx=20, pady=(10, 0))

        self.slider_conf = ctk.CTkSlider(self.frame_menu, from_=0.10, to=0.90, number_of_steps=80, command=self.actualizar_confianza)
        self.slider_conf.set(self.confianza)
        self.slider_conf.grid(row=2, column=0, padx=20, pady=(5, 15))

        # --- NUEVO: Interruptor de Preprocesamiento ---
        self.switch_filtro = ctk.CTkSwitch(self.frame_menu, text="✨ Activar Filtro CV2", variable=self.usar_filtro, font=ctk.CTkFont(weight="bold"))
        self.switch_filtro.grid(row=3, column=0, padx=20, pady=(0, 20))

        # Botones de Acción
        self.btn_foto = ctk.CTkButton(self.frame_menu, text="📸 Analizar Foto", command=self.etapa_1_foto, height=40)
        self.btn_foto.grid(row=4, column=0, padx=20, pady=10)

        self.btn_webcam = ctk.CTkButton(self.frame_menu, text="🎥 Iniciar Cámara", command=self.toggle_webcam, height=40, fg_color="#2ecc71", hover_color="#27ae60")
        self.btn_webcam.grid(row=5, column=0, padx=20, pady=10)

        self.lbl_estado = ctk.CTkLabel(self.frame_menu, text="🟢 Estado: Esperando...", font=ctk.CTkFont(size=12, weight="bold"), text_color="#f1c40f")
        self.lbl_estado.grid(row=6, column=0, padx=20, pady=20)

        self.btn_salir = ctk.CTkButton(self.frame_menu, text="🚪 Salir", command=self.salir, height=40, fg_color="#e74c3c", hover_color="#c0392b")
        self.btn_salir.grid(row=8, column=0, padx=20, pady=20, sticky="s")

        # ================= PANEL PRINCIPAL =================
        self.frame_visor = ctk.CTkFrame(self.root, corner_radius=15, fg_color="gray10")
        self.frame_visor.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.frame_visor.grid_rowconfigure(0, weight=1)
        self.frame_visor.grid_columnconfigure(0, weight=1)

        self.panel_video = ctk.CTkLabel(self.frame_visor, text="Área de Visión Artificial\n\nEl feed de la cámara aparecerá aquí.", font=ctk.CTkFont(size=18), text_color="gray40")
        self.panel_video.grid(row=0, column=0, sticky="nsew")


    # --- NUEVA FUNCIÓN: El "Truco" Matemático ---
    def preprocesar_imagen(self, img):
        """Aumenta el contraste y brillo de la cámara para simular una foto de Google"""
        if self.usar_filtro.get():
            # cv2.convertScaleAbs modifica los píxeles. 
            # alpha (contraste) > 1 lo aumenta. beta (brillo) suma luz.
            img_mejorada = cv2.convertScaleAbs(img, alpha=1.3, beta=20)
            return img_mejorada
        return img

    def actualizar_confianza(self, valor):
        self.confianza = float(valor)
        self.lbl_slider.configure(text=f"Sensibilidad: {int(self.confianza*100)}%")

    def etapa_1_foto(self):
        self.detener_webcam()
        ruta_imagen = filedialog.askopenfilename(title="Selecciona una foto", filetypes=[("Imágenes", "*.jpg *.jpeg *.png")])
        
        if len(ruta_imagen) > 0:
            self.lbl_estado.configure(text="⏳ Analizando...", text_color="#3498db")
            self.root.update()

            # Leer la imagen con OpenCV para aplicarle el filtro si está activo
            frame = cv2.imread(ruta_imagen)
            frame = self.preprocesar_imagen(frame)

            resultados = self.model.predict(frame, conf=self.confianza)
            frame_anotado = resultados[0].plot()

            self.mostrar_en_panel(frame_anotado)
            self.lbl_estado.configure(text="✅ Análisis completado", text_color="#2ecc71")

    def toggle_webcam(self):
        if not self.webcam_activa:
            self.iniciar_webcam()
        else:
            self.detener_webcam()

    def iniciar_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se detectó cámara.")
            return

        self.webcam_activa = True
        self.lbl_estado.configure(text="🔴 Cámara en vivo", text_color="#e74c3c")
        self.btn_webcam.configure(text="⏹ Detener Cámara", fg_color="#e67e22", hover_color="#d35400")
        self.actualizar_frame()

    def actualizar_frame(self):
        if self.webcam_activa and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 1. Pasamos el cuadro por el filtro matemático (si está activo)
                frame = self.preprocesar_imagen(frame)

                # 2. Le pasamos el cuadro ya mejorado a la Inteligencia Artificial
                resultados = self.model.predict(frame, conf=self.confianza, verbose=False)
                frame_anotado = resultados[0].plot()
                
                self.mostrar_en_panel(frame_anotado)

            self.root.after(15, self.actualizar_frame)

    def detener_webcam(self):
        self.webcam_activa = False
        if self.cap:
            self.cap.release()
        
        self.btn_webcam.configure(text="🎥 Iniciar Cámara Web", fg_color="#2ecc71", hover_color="#27ae60")
        self.lbl_estado.configure(text="🟢 Esperando...", text_color="#f1c40f")
        self.panel_video.configure(image='', text="Área de Visión Artificial\n\nEl feed de la cámara aparecerá aquí.")

    def mostrar_en_panel(self, cv_img):
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail((700, 500))
        img_ctk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=img_pil.size)
        self.panel_video.configure(image=img_ctk, text="")

    def salir(self):
        self.detener_webcam()
        self.root.destroy()

if __name__ == "__main__":
    ventana_principal = ctk.CTk()
    app = FrutVIA_App(ventana_principal)
    ventana_principal.mainloop()