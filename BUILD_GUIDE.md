# SpaceTeknopoliVision — Çapraz Platform C++ (`make` / `cmake`) ve Python Kurulum Kılavuzu

Bu doküman, SpaceTeknopoliVision C++20 çekirdeğinin (`libstv_core.a` ve `stv_unit_tests`) ve Python paketinin **macOS**, **Windows** ve **Linux (Raspberry Pi 5 dahil)** üzerinde nasıl kurulup derleneceğini adım adım açıklar.

`Makefile` dosyası işletim sistemini (`macOS`, `Windows`, `Linux`) ve işlemci mimarisini (`arm64` / `aarch64` / `x86_64`) otomatik algılayarak uygun derleyici, SIMD bayrakları ve sistem kütüphanelerini kendisi seçer.

---

## 1. Hızlı Komut Özeti (Tüm Platformlar)

| Komut | Açıklama |
| :--- | :--- |
| `make info` | Algılanan işletim sistemi, kabuk, derleyici (`CXX`) ve bayrakları (`CXXFLAGS`, `LDFLAGS`) gösterir. |
| `make build` / `make all` | `build/libstv_core.a` statik kütüphanesini ve `build/stv_unit_tests` (Windows'ta `.exe`) test ikilisini derler. |
| `make -j8 all` / `make -j8 build` | **8 çekirdek paralel hızlı derleme** yapar (macOS ve Windows PC için `-j8`, Raspberry Pi 5 için `-j4` önerilir). |
| `make clean && make -j8 all` | Mevcut `build/` klasörünü silip sıfırdan 8 çekirdekle tam yeniden derleme yapar. |
| `make test` | Derlenen C++ birim test paketini çalıştırır. |
| `make clean` | `build/` klasörünü tamamen temizler. |
| `make cmake-build` | CMake ile Release derlemesi yapar (özellikle Visual Studio / MSVC için idealdir). |
| `make cmake-test` | CMake ile derleyip `ctest` üzerinden testleri çalıştırır. |

---

## 2. macOS Kurulumu (Apple Silicon M1/M2/M3/M4 & Intel)

### Ön Gereksinimler
1. **Xcode Command Line Tools** (`clang++` ve `make` içerir):
   ```bash
   xcode-select --install
   ```
2. *(Opsiyonel)* CMake kullanmak için Homebrew ile:
   ```bash
   brew install cmake
   ```

### Derleme ve Test
```bash
cd SpaceTeknopoliVision
make info
make -j8 build
make test
```
* Apple Silicon (`arm64`) üzerinde `clang++` ve `-mcpu=apple-m1` otomatik seçilir.
* Intel Mac (`x86_64`) üzerinde `clang++` ve `-mavx2 -mfma` otomatik seçilir.

---

## 3. Windows Kurulumu (10 / 11)

Windows üzerinde iki farklı derleme yöntemi desteklenmektedir:

### Yöntem A: MSYS2 / MinGW-w64 ile Doğrudan `make` Kullanımı (Önerilen)
1. [MSYS2](https://www.msys2.org/) kurucusunu indirip kurun (varsayılan dizin: `C:\msys64`).
2. **MSYS2 UCRT64** terminalini açın ve C++20 derleyicisi ile `make` araçlarını kurun:
   ```bash
   pacman -Syu
   pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake make
   ```
3. Windows **Ortam Değişkenleri (PATH)** içine şu iki dizini ekleyin:
   * `C:\msys64\ucrt64\bin`
   * `C:\msys64\usr\bin`
4. Yeni bir PowerShell, CMD veya Git Bash terminali açıp doğrulayın:
   ```powershell
   g++ --version
   make --version
   ```
5. Proje dizininde derleyin ve test edin:
   ```powershell
   cd SpaceTeknopoliVision
   make info
   make -j8 build
   make test
   ```
   * `Makefile` Windows'u (`OS=Windows_NT`) otomatik algılar, `-lpsapi` kütüphanesini bağlar ve çıktıyı `build\stv_unit_tests.exe` olarak üretir. Hem `cmd.exe` / PowerShell hem de Git Bash / MSYS2 kabuklarında sorunsuz çalışır.

### Yöntem B: Visual Studio (MSVC) + CMake ile Derleme
1. **Visual Studio Build Tools** ("Desktop development with C++" iş yükü) ve **CMake** kurun.
2. **Developer PowerShell for VS** üzerinden çalıştırın:
   ```powershell
   cd SpaceTeknopoliVision
   cmake -B build/cmake -DCMAKE_BUILD_TYPE=Release
   cmake --build build/cmake --config Release --parallel
   ctest --test-dir build/cmake -C Release --output-on-failure
   ```
   *(Sisteminizde `make` yüklüyse kısaca `make cmake-build` ve `make cmake-test` komutlarını da kullanabilirsiniz.)*

---

## 4. Linux ve Raspberry Pi 5 Kurulumu (Debian / Ubuntu / Raspberry Pi OS)

### Ön Gereksinimler
Debian, Ubuntu veya Raspberry Pi OS (64-bit `aarch64`) üzerinde gerekli derleme araçlarını tek komutla kurun:
```bash
sudo apt update
sudo apt install -y build-essential make cmake git
```
*(İsteğe bağlı olarak Clang kullanmak isterseniz `sudo apt install -y clang` ekleyip `make CXX=clang++ build` çalıştırabilirsiniz.)*

### Derleme ve Test
```bash
cd SpaceTeknopoliVision
make info
make -j4 build
make test
```
* **Raspberry Pi 5 (`aarch64` / Cortex-A76):** `g++`, `-march=armv8.2-a+fp16+dotprod` (NEON + FP16 + DotProd) ve `-lpthread -ldl` otomatik seçilir.
* **Linux PC / Sunucu (`x86_64`):** `g++`, `-mavx2 -mfma` ve `-lpthread -ldl` otomatik seçilir.

---

## 5. Python Ortamı Kurulumu (Tüm Platformlar)

C++ çekirdeği derlendikten sonra Python paketini (`stv` CLI ve bağımlılıklar: `torch`, `numpy`, `scipy`, `pydantic`, `pillow`, `pyyaml`, `cryptography`) sanal ortamınıza (venv / conda) kurun:

```bash
# Sanal ortam oluşturma (henüz yoksa)
python3 -m venv venv

# Sanal ortamı aktifleştirme:
# macOS / Linux / Raspberry Pi 5:
source venv/bin/activate
# Windows PowerShell:
# .\venv\Scripts\Activate.ps1

# Paketi geliştirilebilir (editable) modda kurma:
pip install -e .

# Kurulum doğrulama:
python -c "import spaceteknopolivision; print('OK:', spaceteknopolivision.__file__)"
stv --help
```

---

## 6. Sık Karşılaşılan Durumlar ve İpuçları

* **Derleyiciyi Manuel Seçmek:**
  Varsayılan derleyiciyi geçersiz kılmak için:
  ```bash
  make clean && make CXX=clang++ -j4 build
  ```
* **Özel Mimari Bayrağı Vermek:**
  Çok eski bir x86_64 işlemcide AVX2 desteği yoksa:
  ```bash
  make clean && make ARCH_FLAGS="" -j4 build
  ```
* **`make: Nothing to be done for 'all'` Çıktısı:**
  Bu bir hata değildir; `build/` içindeki dosyalar zaten günceldir ve son derlemeden beri C++ kaynak dosyalarında değişiklik yapılmamıştır. Sıfırdan yeniden derlemek için:
  ```bash
  make clean && make -j8 all
  ```
* **Platform Değişikliği Sonrası Temizlik:**
  Proje klasörünü macOS'tan Linux'a veya Windows'a kopyaladıysanız, eski `.o` / `.a` dosyalarını temizlemek için ilk derlemeden önce mutlaka `make clean` çalıştırın (`make clean && make -j8 all` veya Raspberry Pi 5'te `make clean && make -j4 all`).
