<!--
 CUDAPROTO
 Copyright 2026 German Peña (germanpet)
 SPDX-License-Identifier: Apache-2.0
-->

# cudaproto v0.4

**CUDA Driver API dinámica · PTX 3.0 · Inferencia GGUF local**

Proyecto experimental para ejecutar kernels CUDA e inferencia local en una **NVIDIA GeForce GT 620 (Fermi, `sm_21`)**, sin instalar CUDA Toolkit. La biblioteca carga la Driver API de NVIDIA dinámicamente y utiliza PTX 3.0 para `sm_20`, compilado mediante el JIT del controlador.

El motor mínimo `engine` está escrito en C11 e implementa tokenización, atención, RoPE, RMSNorm, caché KV y matvec. El objetivo es disponer de una base pequeña y portable para experimentar con inferencia y futuras integraciones de mensajería.

## Hardware de referencia

| Componente | Configuración probada |
| --- | --- |
| GPU | NVIDIA GeForce GT 620 |
| Arquitectura | Fermi, Compute Capability 2.1 (`sm_21`) |
| VRAM | 2048 MB |
| Identificador PCI | `PCI\\VEN_10DE&DEV_0F01&SUBSYS_923119DA&REV_A1` |
| Controlador | NVIDIA 391.35 (`23.21.13.9135`), 2018-03-22 |
| Ruta de ejecución | Driver API dinámica y JIT de PTX |

El identificador corresponde a la tarjeta probada (ZOTAC, revisión A1). Las mediciones son compatibles con las limitaciones de esta plataforma y la sobrecarga de WDDM/PCIe; no se ha identificado un bloqueo artificial del controlador que pueda eliminarse. El ancho de banda de streaming observado fue de aproximadamente 7 GB/s.

## Resultados de referencia

| Prueba | Resultado |
| --- | --- |
| `bench` | **10/10 kernels OK** |
| `matmul_tiled`, N=512 | **28.47 GFLOP/s**, 2.9x frente a CPU |
| `mandelbrot`, 1280×720, 600 iteraciones | **20.9x**, 0 píxeles diferentes |
| `engine.exe`, SmolLM2-135M Q4_0, 32 tokens | **16.99 tok/s** |
| Prefill / decode | 1749.0 ms / 1883.0 ms |

Los diez kernels validados son `vec_add`, `saxpy`, `reduce_sum`, `matmul`, `mandelbrot`, `matmul_tiled`, `gemv`, `gemv_q4_0`, `gemv_q4_1` y `gemv_q8_0`.

Las cifras son mediciones de referencia, no garantías. Dependen del modelo, prompt, temperatura, controlador, caché y configuración. Las comparaciones de `bench` usan una referencia CPU monohilo sin BLAS.

## Compilación en Windows

Requisitos: Git, MinGW/GCC para Windows y un controlador NVIDIA compatible. No se requiere CUDA Toolkit. En una GPU distinta, verificar la capacidad de cómputo y la compatibilidad del PTX con el JIT del controlador.

```bat
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>
build_mingw.bat norun
```

El script genera `build\\mycuda.dll`, `build\\libmycuda.a` y los ejecutables de prueba.

```bat
build\\router_bench.exe 1024
build\\router_bench.exe 2048
build\\resident_bench.exe 1024 20
build\\qtype_test.exe
```

Alternativa MSVC: ejecutar `build.bat` y después `router_bench.exe 1024`.

En Linux, si el entorno y el controlador son compatibles:

```bash
make && ./router_bench 1024
```

## Motor GGUF

Descargar el modelo por separado y colocarlo en la raíz del proyecto. Ejemplo:

```bat
set ENGINE_TIMING=1
build\\engine.exe SmolLM2-135M-Instruct-Q4_0.gguf "Hello" 32
```

Los argumentos son la ruta del modelo, el prompt y el máximo de tokens. Por defecto, el motor usa CUDA para matvec y CPU para atención y normalización. Los tensores no compatibles con GPU permanecen en CPU.

| Variable | Función |
| --- | --- |
| `ENGINE_CPU=1` | Fuerza la ruta CPU. |
| `ENGINE_RAW=1` | Omite el prompt de chat de SmolLM2. |
| `ENGINE_BOS=1` | Inserta BOS si no está presente al inicio. |
| `ENGINE_LAYERS=N` | Limita los bloques cargados para pruebas. |
| `ENGINE_TIMING=1` | Imprime backend, prefill, decode, tokens y velocidad. |
| `ENGINE_DEBUG=1` | Activa diagnóstico de carga, tokens y activaciones. |

### Estado del motor

- Tokenizador BPE/GPT-2 y arquitectura Llama para el modelo probado.
- Atención, RoPE, RMSNorm, caché KV y muestreo greedy.
- Validación de límites de prompt y contexto, búsquedas de archivo de 64 bits y liberación de recursos al finalizar.
- Depuración del tokenizador y la caché KV; decodificación byte-level BPE y separación del ruido de `ENGINE_DEBUG`.
- Pruebas anteriores: 16.19 tok/s con 8 tokens y 7.93 tok/s con 20 tokens; referencia CPU de aproximadamente 4.44–4.45 tok/s. Las longitudes de prueba son distintas y no deben interpretarse como una comparación controlada.

Pendientes cosméticos: insertar un salto de línea antes de la telemetría cuando corresponda y completar la normalización de tokens especiales como `<|im_end|>` al imprimir.

## API

### Punteros host y selección de ruta

Las funciones `mcHost*F32` son síncronas y reciben punteros de RAM. `MC_ROUTE_AUTO` envía `vec_add`, `saxpy` y `reduce_sum` a CPU mientras las entradas no estén residentes en el workspace. Tras una llamada GPU forzada, puede reutilizar las entradas residentes y seleccionar GPU. Para matmul, se usa GPU si hay un kernel disponible y CPU en caso contrario.

- `mcGetAutoRoute()` expone la decisión de ruta.
- `mcInvalidateHostResidency()` debe llamarse si se modifica un buffer host en sitio.
- `MC_ROUTE_CPU` y `MC_ROUTE_GPU` fuerzan el backend. Si no hay kernel, la ruta GPU forzada devuelve `MC_ERROR_NOT_SUPPORTED`.
- No se reintenta automáticamente un error de ejecución GPU. La política AUTO es heurística, no calibrada.

El workspace GPU crece según necesidad y se reutiliza. Las entradas se identifican por puntero y tamaño; la reutilización evita volver a copiar los datos. Liberar con `mcReleaseWorkspace()` o `mcShutdown()`. No se usa memoria host pinned.

Los tiempos son de pared en milisegundos, no eventos CUDA. El total incluye inicialización y reserva inicial del workspace; H2D, kernel (lanzamiento y sincronización) y D2H se reportan por separado. En CPU solo el total es significativo.

### Punteros de dispositivo

La API original (`mcMalloc`, `mcVecAddF32`, `mcSaxpyF32`, etc.) acepta punteros de dispositivo y permite encadenar kernels sin copiar a RAM. No mezclar punteros host y de dispositivo. La API es de un solo hilo. La reducción host nueva reutiliza el escalar de salida; la API original conserva su asignación temporal.

### Multiplicación de matrices

`matmul` utiliza tiles de 16×16 en memoria compartida si el JIT funciona; de lo contrario, usa el kernel naive si está disponible. No se garantiza que tiled sea más rápido.

`mcMatMulF32Variant()` permite elegir `MC_MATMUL_NAIVE` o `MC_MATMUL_TILED`. `MC_MATMUL_AUTO` usa naive para matrices menores de 64×64 y tiled para matrices mayores si está disponible. El umbral puede cambiarse mediante `mcSetMatMulAutoThreshold()` o `MC_MATMUL_AUTO_THRESHOLD`; el valor `0` fuerza tiled para cualquier matriz positiva.

Variables del shim: `MC_FORCE_CPU=1`, `MC_LOG=ruta`, `MC_DUMP_PTX=1`.

## Benchmarks

- **`router_bench`**: compara AUTO, CPU y GPU para vec_add, saxpy, reduce_sum y matmul. Reporta H2D, kernel, D2H y total, y comprueba resultados. `N` es el lado de la matriz y los vectores tienen `N*N` elementos. La primera ejecución incluye inicialización; repetir para observar el efecto del workspace. Las matrices grandes pueden tardar mucho.
- **`bench`**: conserva Mandelbrot y las pruebas anteriores; compara matmul AUTO, naive y tiled por separado. Revisar el estado de cada línea y el reporte JIT ante errores GPU.
- **`resident_bench`**: mantiene A y B en el dispositivo, sincroniza cada lanzamiento y mide el promedio de kernel, H2D inicial y D2H final. Argumentos: N e iteraciones (por defecto 1024 y 20).
- **`qtype_test`**: valida los kernels GPU Q4_1 y Q8_0 frente a CPU.

## llama.cpp con CUDAPROTO

`build_llama_cudaproto.bat` configura y compila una copia local de llama.cpp con el backend `ggml-cudaproto`. El backend ejecuta `MUL_MAT` para Q4_0, Q4_1, Q8_0 y F32 en la GT 620; atención, RoPE, RMSNorm y caché KV siguen en CPU.

```bat
build_llama_cudaproto.bat
set GGML_CUDAPROTO_ENABLE=1
llama.cpp\\build-cudaproto\\bin\\llama-cli.exe --list-devices
llama.cpp\\build-cudaproto\\bin\\llama-cli.exe ^
  -m SmolLM2-135M-Instruct-Q4_0.gguf ^
  -dev CUDAPROTO -ngl 0 -ot "token_embd.weight=CPU" -nkvo ^
  -p "Hello" -n 20 --temp 0
```

El backend es opt-in: sin `GGML_CUDAPROTO_ENABLE=1`, llama.cpp usa CPU normal. El comando anterior mantiene el modelo y el KV-cache en CPU, aunque el dispositivo aparezca como `CUDAPROTO: GeForce GT 620`.

Para SmolLM2-135M, el CPU optimizado de llama.cpp sigue siendo más rápido: aproximadamente 206 tok/s, frente a 120 tok/s con lm_head en GPU y 157 tok/s con fallback CPU vía CUDAPROTO. Son resultados de configuraciones distintas; no se recomienda sustituir automáticamente el backend CPU para este modelo. El beneficio con matrices mayores requiere validación adicional.

`install_cudaproto_llama.bat` instala el backend dinámico junto al `llama-cli.exe` encontrado en `PATH`.

## Limitaciones conocidas

- El motor se ha probado con SmolLM2-135M-Instruct Q4_0; no se garantiza compatibilidad general con otros GGUF o arquitecturas.
- Las rutas de cálculo documentadas incluyen Q4_0, Q4_1, Q8_0 y F32; la compatibilidad depende de la operación y del tensor.
- La arquitectura y los metadatos `llama.*` deben ser compatibles con el motor.
- No hay memoria host pinned, eventos CUDA para medición ni API multihilo.
- El motor no incluye servidor HTTP, cola de mensajes ni sesiones persistentes.

## Referencia para tarjetas más capaces

- Mantener `mycuda.dll` y `engine.c` como capa mínima de Driver API.
- Adaptar los kernels PTX a la arquitectura objetivo y validar contra CPU.
- Medir VRAM antes de ampliar workspace y contexto.
- Mantener atención, caché KV y tokenizador fuera de GPU hasta medir una ventaja real.
- Repetir pruebas con el mismo modelo y prompt, usando `ENGINE_TIMING=1`, y comparar con llama.cpp.

## Base para chatbot o WhatsApp

El motor entrega texto por `stdout`. Para una integración:

1. Envolver `engine.exe` o la biblioteca en un servicio ligero (Python, Node.js, Go o C#).
2. Mantener historial acotado por sesión y limitar contexto y tokens.
3. Serializar el acceso a GPU mediante una cola y limitar concurrencia.
4. Conectar WhatsApp Business API, Telegram o un webhook propio, validando firmas y payloads.
5. Aplicar timeouts, reintentos seguros, control de abuso y registros sin datos personales.
6. Separar mensajería e inferencia; medir latencia de extremo a extremo.

## Publicación y seguridad

Publicar fuentes, scripts, `README.md`, `include\\mycuda.h` y licencias. Descargar los modelos por separado. No incluir `.gguf`, `.dll`, `.exe`, cachés de compilación, salidas de `ENGINE_DEBUG`, credenciales ni rutas o datos personales.

---

## License

Copyright © 2026 German Peña (germanpet).

Licensed under the Apache License, Version 2.0.

See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Author

**German Peña (germanpet)**

GeekNome · Bioinformatics Division

Email: germanpet@geeknome.com
