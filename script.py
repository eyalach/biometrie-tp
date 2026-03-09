# TP04 : Reconnaissance faciale par PCA
# Nom : Lachheb Eya
# Classe : SSIRF-F
import cv2
import numpy as np
import os


class FaceRecognitionPCA:
    def __init__(self, n_components=30):
        # Charge le classificateur Haar Cascade intégré à OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.face_cascade.empty():
            raise RuntimeError("Impossible de charger haarcascade_frontalface_default.xml")

        self.n_components = n_components
        
        self.mean = None
        self.eigenvectors = None
        self.projections = None
        self.labels = None          
        self.label_names = None     


    def detect_face(self, image):
        if image is None:
            return None
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,       
            minNeighbors=4,         
            minSize=(40, 40)
        )
        
        if len(faces) == 0:
            return None
            
        # On prend le visage le plus grand
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        
        face = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face, (100, 100))
        
        return face_resized


    def load_dataset(self, dataset_path):
        X = []
        y = []
        label_names = []
        label_counter = 0
        
        for person_name in sorted(os.listdir(dataset_path)): 
            person_dir = os.path.join(dataset_path, person_name)
            if not os.path.isdir(person_dir):
                continue
                
            label_names.append(person_name)
            print(f"  → Chargement personne : {person_name}")
            
            for img_file in os.listdir(person_dir):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(person_dir, img_file)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"    → Échec lecture : {img_file}")
                    continue
                    
                face = self.detect_face(img)
                if face is None:
                    print(f"    → Aucun visage détecté dans : {img_file}")
                    continue
                    
                face_vec = face.flatten().astype(np.float32)
                X.append(face_vec)
                y.append(label_counter)
            
            if any(lab == label_counter for lab in y):
                label_counter += 1
        
        if not X:
            raise ValueError("Aucun visage valide n'a été détecté dans le dataset")
        
        X = np.array(X)
        y = np.array(y)
        self.label_names = label_names
        
        print(f"\nDataset chargé : {X.shape[0]} visages | {len(label_names)} personnes")
        return X, y


    def compute_pca(self, X):
        if X.shape[0] == 0:
            raise ValueError("Aucun visage pour calculer la PCA")
            
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        
        self.eigenvectors = Vt[:self.n_components]
        self.projections = X_centered @ self.eigenvectors.T


    def project(self, face_image):
        if face_image is None:
            return None
        face_vec = face_image.flatten().astype(np.float32)
        face_centered = face_vec - self.mean
        return face_centered @ self.eigenvectors.T


    def recognize(self, image_path, threshold=3500):
        img = cv2.imread(image_path)
        if img is None:
            print(f"ERREUR : impossible de lire l'image : {image_path}")
            print(f"  → Fichier existe ? {os.path.exists(image_path)}")
            return None, None, "Erreur lecture image", None, None
            
        face = self.detect_face(img)
        if face is None:
            return None, None, "Aucun visage détecté", img, None
            
        proj_test = self.project(face)
        distances = np.linalg.norm(self.projections - proj_test, axis=1)
        
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        
        label_idx = self.labels[min_idx]
        identity = self.label_names[label_idx]
        
        decision = "Match" if min_dist < threshold else "No Match"
        
        return identity, min_dist, decision, img, face


#                  Programme principal

if __name__ == "__main__":
    
    model = FaceRecognitionPCA(n_components=30)
    
    
    dataset_path    = "dataset"
    #test_image_path = "dataset/lagertha/image1.png"   
    test_image_path = "dataset/ragnar/img1.png"     
    threshold = 3500                                     
    
    
    print("Dossier courant :", os.getcwd())
    print("Dataset existe ? :", os.path.exists(dataset_path))
    print("Image test existe ? :", os.path.exists(test_image_path))
    print("Chemin complet image test :", os.path.abspath(test_image_path))
    
    print("\n1. Chargement du dataset...")
    X, y = model.load_dataset(dataset_path)
    
    model.labels = y   
    
    print("\n2. Calcul PCA...")
    model.compute_pca(X)
    
    print("\n3. Reconnaissance...")
    identity, min_dist, decision, img, face_crop = model.recognize(test_image_path, threshold)
    
    if identity is None:
        print("→", decision)
    else:
        print(f"\nRésultat :")
        print(f"  Distance minimale : {min_dist:.1f}")
        print(f"  Identité prédite  : {identity}")
        print(f"  Décision          : {decision}")
        
        if img is not None:
            cv2.imshow("Résultat - Reconnaissance", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()