import cv2
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
from ultralytics import YOLO

# --- Configuración del Diseño Moderno ---
ctk.set_appearance_mode("dark")  # Modo oscuro activado por defecto
ctk.set_default_color_theme("blue")  # Tema de colores principal

class FrutVIA_App:
    def __init__(self, root):
        self.root = root
        self.root.title("FrutVIA - Sistema de Visión Artificial")
        self.root.geometry("950x650") # Ventana un poco más ancha para el menú
        self.root.minsize(800, 500)

        # --- Cargar Modelo de IA Entrenado ---
        print("Cargando modelo entrenado (best.pt)...")
        self.model = YOLO('best.pt')
        self.confianza = 0.80

        # --- Variables de Control ---
        self.cap = None
        self.webcam_activa = False

        # --- Interfaz Gráfica (UI) ---
        self.crear_interfaz()

    def crear_interfaz(self):
        # Configurar un diseño de 1 fila y 2 columnas (Menú a la izquierda, Video a la derecha)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        # ================= PANEL LATERAL (MENÚ) =================
        self.frame_menu = ctk.CTkFrame(self.root, width=250, corner_radius=0)
        self.frame_menu.grid(row=0, column=0, sticky="nsew")
        self.frame_menu.grid_rowconfigure(5, weight=1) # Empuja el botón salir hacia abajo

        # Título y Logo
        self.lbl_titulo = ctk.CTkLabel(self.frame_menu, text="🍎 FrutVIA", font=ctk.CTkFont(size=26, weight="bold"))
        self.lbl_titulo.grid(row=0, column=0, padx=20, pady=(30, 10))

        # Instrucciones de uso (Intuitivo)
        texto_instrucciones = (
            "Sistema de reconocimiento\n"
            "mediante Redes Neuronales.\n\n"
            "Instrucciones:\n"
            "1. Sube una foto para analizar.\n"
            "2. O enciende la cámara y\nmuestra la fruta a la lente."
        )
        self.lbl_info = ctk.CTkLabel(self.frame_menu, text=texto_instrucciones, font=ctk.CTkFont(size=13), justify="center", text_color="gray70")
        self.lbl_info.grid(row=1, column=0, padx=20, pady=(10, 30))

        # Botones de Acción
        self.btn_foto = ctk.CTkButton(self.frame_menu, text="📸 Analizar Foto Estática", command=self.etapa_1_foto, height=40)
        self.btn_foto.grid(row=2, column=0, padx=20, pady=10)

        self.btn_webcam = ctk.CTkButton(self.frame_menu, text="🎥 Iniciar Cámara Web", command=self.toggle_webcam, height=40, fg_color="#2ecc71", hover_color="#27ae60")
        self.btn_webcam.grid(row=3, column=0, padx=20, pady=10)

        # Indicador de estado para el usuario
        self.lbl_estado = ctk.CTkLabel(self.frame_menu, text="🟢 Estado: Esperando acción...", font=ctk.CTkFont(size=12, weight="bold"), text_color="#f1c40f")
        self.lbl_estado.grid(row=4, column=0, padx=20, pady=20)

        # Botón Salir (Al fondo)
        self.btn_salir = ctk.CTkButton(self.frame_menu, text="🚪 Salir", command=self.salir, height=40, fg_color="#e74c3c", hover_color="#c0392b")
        self.btn_salir.grid(row=5, column=0, padx=20, pady=20, sticky="s")


        # ================= PANEL PRINCIPAL (VISOR) =================
        self.frame_visor = ctk.CTkFrame(self.root, corner_radius=15, fg_color="gray10")
        self.frame_visor.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.frame_visor.grid_rowconfigure(0, weight=1)
        self.frame_visor.grid_columnconfigure(0, weight=1)

        # Pantalla de video
        texto_visor = "Área de Visión Artificial\n\nEl feed de la cámara aparecerá aquí."
        self.panel_video = ctk.CTkLabel(self.frame_visor, text=texto_visor, font=ctk.CTkFont(size=18), text_color="gray40")
        self.panel_video.grid(row=0, column=0, sticky="nsew")


    # --- Lógica de la Etapa 1 (Foto) ---
    def etapa_1_foto(self):
        self.detener_webcam()
        
        ruta_imagen = filedialog.askopenfilename(title="Selecciona una foto", filetypes=[("Imágenes", "*.jpg *.jpeg *.png")])
        
        if len(ruta_imagen) > 0:
            self.lbl_estado.configure(text="⏳ Analizando fotografía...", text_color="#3498db")
            self.root.update()

            resultados = self.model.predict(ruta_imagen, conf=self.confianza)
            frame_anotado = resultados[0].plot()

            self.mostrar_en_panel(frame_anotado)
            self.lbl_estado.configure(text="✅ Análisis completado", text_color="#2ecc71")

    # --- Lógica de la Etapa 2 (Webcam) ---
    def toggle_webcam(self):
        if not self.webcam_activa:
            self.iniciar_webcam()
        else:
            self.detener_webcam()

    def iniciar_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error de Hardware", "No se detectó ninguna cámara conectada.")
            return

        self.webcam_activa = True
        self.lbl_estado.configure(text="🔴 Cámara en vivo (Leyendo)", text_color="#e74c3c")
        self.btn_webcam.configure(text="⏹ Detener Cámara", fg_color="#e67e22", hover_color="#d35400")
        self.actualizar_frame()

    def actualizar_frame(self):
        if self.webcam_activa and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                resultados = self.model.predict(frame, conf=self.confianza, verbose=False)
                frame_anotado = resultados[0].plot()
                self.mostrar_en_panel(frame_anotado)

            self.root.after(15, self.actualizar_frame)

    def detener_webcam(self):
        self.webcam_activa = False
        if self.cap:
            self.cap.release()
        
        self.btn_webcam.configure(text="🎥 Iniciar Cámara Web", fg_color="#2ecc71", hover_color="#27ae60")
        self.lbl_estado.configure(text="🟢 Estado: Esperando acción...", text_color="#f1c40f")
        self.panel_video.configure(image='', text="Área de Visión Artificial\n\nEl feed de la cámara aparecerá aquí.")

    # --- Funciones Auxiliares ---
    def mostrar_en_panel(self, cv_img):
        """Convierte la imagen de OpenCV para mostrarla en el entorno moderno de CustomTkinter"""
        img_rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Redimensionamos respetando el diseño
        img_pil.thumbnail((700, 500))
        
        # Usamos el nuevo sistema de imágenes de CTk
        img_ctk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=img_pil.size)

        self.panel_video.configure(image=img_ctk, text="")

    def salir(self):
        self.detener_webcam()
        self.root.destroy()

# --- Ejecución de la App ---
if __name__ == "__main__":
    ventana_principal = ctk.CTk()
    app = FrutVIA_App(ventana_principal)
    ventana_principal.mainloop()