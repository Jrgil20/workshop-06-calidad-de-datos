#!/usr/bin/env python3
"""Build the curated EXP-06 training and validation seed pools.

Training and validation archetypes are authored independently (disjoint seed IDs,
different variable naming, libraries/APIs and code idioms) so that val_set cannot
be derived from training seeds by a trivial flip or suffix trick.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _entry(seed_id, split, category, vuln_type, language, archetype, description, code, motivo):
    estado = "VULNERABLE" if category == "pos" else "SEGURO"
    return {
        "seed_id": seed_id,
        "split": split,
        "category": category,
        "vulnerability_type": vuln_type,
        "language": language,
        "archetype": archetype,
        "description": description,
        "code": code.strip("\n"),
        "ground_truth": estado,
        "expected_estado": estado,
        "canonical_motivo": motivo,
        "canonical_response": json.dumps(
            {"estado": estado, "motivo": motivo}, ensure_ascii=False
        ),
    }


def S(*args, **kwargs):
    return _entry(*args, **kwargs)


TRAIN = [
    # ---------------- Positive (VULNERABLE) training archetypes ----------------
    S("train_sqli_01", "train", "pos", "sqli", "python", "sqlite3_fstring",
      "SQL injection via f-string interpolation in sqlite3 query",
      """
def buscar_usuario(conn, nombre):
    cursor = conn.cursor()
    consulta = f"SELECT * FROM usuarios WHERE nombre = '{nombre}'"
    cursor.execute(consulta)
    return cursor.fetchone()
""",
      "El valor de nombre se interpola directamente con una f-string dentro de la consulta SQL, permitiendo que una entrada maliciosa altere la cláusula WHERE e inyecte código SQL."),
    S("train_sqli_02", "train", "pos", "sqli", "javascript", "mysql_template_literal",
      "SQL injection through template literal concatenation in mysql query",
      """
app.get('/usuario', (req, res) => {
  const sql = `SELECT id, email FROM usuarios WHERE email = '${req.query.email}'`;
  conexion.query(sql, (err, filas) => res.json(filas));
});
""",
      "La consulta SQL se construye con un template literal que inserta req.query.email sin parametrizar, lo que permite a un atacante inyectar condiciones SQL arbitrarias y filtrar datos."),
    S("train_sqli_03", "train", "pos", "sqli", "java", "jdbc_statement_concat",
      "SQL injection via Statement and string concatenation in JDBC",
      """
public Usuario buscar(String usuario) throws SQLException {
    String sql = "SELECT * FROM cuentas WHERE usuario = '" + usuario + "'";
    Statement st = conexion.createStatement();
    ResultSet rs = st.executeQuery(sql);
    return mapear(rs);
}
""",
      "El método concatena el parámetro usuario en la sentencia SQL y la ejecuta con Statement, por lo que la entrada del usuario se interpreta como SQL y habilita inyección clásica."),
    S("train_sqli_04", "train", "pos", "sqli", "php", "mysqli_concat",
      "SQL injection via string interpolation in mysqli query",
      """
<?php
$correo = $_GET['correo'];
$sql = "SELECT * FROM clientes WHERE correo = '$correo'";
$resultado = $mysqli->query($sql);
while ($fila = $resultado->fetch_assoc()) { echo $fila['nombre']; }
?>
""",
      "La variable $correo proveniente de la petición HTTP se concatena directamente en la consulta y se ejecuta con mysqli::query sin marcadores de posición, exponiendo una inyección SQL."),
    S("train_sqli_05", "train", "pos", "sqli", "python", "sqlalchemy_text_fstring",
      "SQL injection via SQLAlchemy text() with f-string interpolation",
      """
from sqlalchemy import text
def buscar_cliente(sesion, correo):
    sql = text(f"SELECT id, nombre FROM clientes WHERE correo = '{correo}'")
    return sesion.execute(sql).fetchall()
""",
      "La consulta se pasa a SQLAlchemy text() como una cadena f-string que incluye correo sin enlazar parámetros, por lo que el motor SQL recibe la entrada como sintaxis y permite inyección."),
    S("train_ssrf_01", "train", "pos", "ssrf", "python", "requests_direct_url",
      "Server-side request forgery fetching an arbitrary user URL with requests",
      """
import requests
def obtener_avatar(url_remota):
    respuesta = requests.get(url_remota, timeout=5)
    return respuesta.content
""",
      "La función realiza una petición HTTP a una URL controlada por el usuario sin validar esquema, host ni rango de red, permitiendo SSRF hacia servicios internos y metadatos cloud."),
    S("train_ssrf_02", "train", "pos", "ssrf", "javascript", "axios_direct_url",
      "Server-side request forgery through axios.get on a user-provided link",
      """
const axios = require('axios');
async function descargarFactura(enlace) {
  const respuesta = await axios.get(enlace);
  return respuesta.data;
}
""",
      "axios.get utiliza directamente el enlace recibido del cliente y además sigue redirecciones por defecto, habilitando peticiones desde el servidor hacia destinos internos o no autorizados."),
    S("train_ssrf_03", "train", "pos", "ssrf", "go", "http_get_query_param",
      "SSRF from http.Get on query parameter URL in Go handler",
      """
func descargarPerfil(w http.ResponseWriter, r *http.Request) {
    destino := r.URL.Query().Get("url")
    resp, err := http.Get(destino)
    if err != nil { http.Error(w, err.Error(), 500); return }
    io.Copy(w, resp.Body)
}
""",
      "El handler pasa el parámetro url directamente a http.Get sin lista de permitidos ni bloqueo de direcciones privadas, generando una vulnerabilidad SSRF con reflexión de la respuesta."),
    S("train_ssrf_04", "train", "pos", "ssrf", "java", "url_open_connection",
      "Server-side request forgery via URL.openConnection on user input",
      """
public String obtenerImagen(String enlace) throws IOException {
    URL url = new URL(enlace);
    HttpURLConnection conexion = (HttpURLConnection) url.openConnection();
    try (InputStream entrada = conexion.getInputStream()) {
        return new String(entrada.readAllBytes());
    }
}
""",
      "Se construye una URL con el enlace externo y se abre una conexión HTTP del servidor sin restricciones de destino, lo que permite acceder a recursos internos mediante SSRF."),
    S("train_path_01", "train", "pos", "path_traversal", "python", "flask_os_path_join",
      "Path traversal via os.path.join with request filename in Flask",
      """
from flask import request, send_file
@app.route('/descargar')
def descargar():
    nombre = request.args.get('archivo')
    ruta = os.path.join('/srv/documentos', nombre)
    return send_file(ruta)
""",
      "os.path.join permite que nombre contenga secuencias ../ y escape del directorio /srv/documentos, de modo que send_file puede entregar archivos arbitrarios del sistema."),
    S("train_path_02", "train", "pos", "path_traversal", "javascript", "node_path_join_read",
      "Path traversal in Node.js fs.readFileSync with path.join",
      """
const fs = require('fs');
const path = require('path');
app.get('/ver', (req, res) => {
  const archivo = path.join('/var/informes', req.query.nombre);
  const contenido = fs.readFileSync(archivo, 'utf8');
  res.send(contenido);
});
""",
      "El parámetro nombre se une a la ruta base con path.join y fs.readFileSync sin normalizar ni verificar que el resultado permanezca dentro de /var/informes, permitiendo traversal con ../../."),
    S("train_path_03", "train", "pos", "path_traversal", "java", "file_string_concat",
      "Path traversal via string concatenation in new File",
      """
@GetMapping("/archivo")
public ResponseEntity<byte[]> verArchivo(@RequestParam String nombre) throws IOException {
    File archivo = new File("/opt/reportes/" + nombre);
    return ResponseEntity.ok(Files.readAllBytes(archivo.toPath()));
}
""",
      "La ruta se forma concatenando el parámetro nombre en new File sin canonicalizar ni comprobar prefijo, permitiendo leer archivos fuera de /opt/reportes mediante segmentos .."),
    S("train_path_04", "train", "pos", "path_traversal", "go", "filepath_join_readfile",
      "Path traversal via filepath.Join and os.ReadFile",
      """
func servirDocumento(w http.ResponseWriter, r *http.Request) {
    nombre := r.URL.Query().Get("archivo")
    ruta := filepath.Join("/datos/publicos", nombre)
    contenido, _ := os.ReadFile(ruta)
    w.Write(contenido)
}
""",
      "El nombre de archivo se concatena con filepath.Join sin limpiar ni validar contención; valores con ../ permiten leer cualquier archivo accesible al proceso del servidor."),
    S("train_race_01", "train", "pos", "race_condition", "python", "file_check_then_create",
      "TOCTOU race condition between os.path.exists and open",
      """
def crear_informe(ruta):
    if not os.path.exists(ruta):
        time.sleep(0.05)
        with open(ruta, 'w') as archivo:
            archivo.write("informe")
""",
      "Existe una condición de carrera TOCTOU entre la comprobación os.path.exists y la creación del archivo; dos procesos pueden pasar la verificación y sobrescribir el mismo recurso."),
    S("train_race_02", "train", "pos", "race_condition", "python", "shared_balance_no_lock",
      "Lost update on shared account balance without lock",
      """
def retirar(cuenta, monto):
    if cuenta['saldo'] >= monto:
        saldo_actual = cuenta['saldo']
        time.sleep(0.01)
        cuenta['saldo'] = saldo_actual - monto
""",
      "La lectura y escritura del saldo no están protegidas por un cerrojo; hilos concurrentes pueden leer el mismo valor y perder actualizaciones, permitiendo sobregiros acumulados."),
    S("train_race_03", "train", "pos", "race_condition", "go", "concurrent_map_write",
      "Concurrent map write in goroutine without synchronization",
      """
func registrar(clave string, valor int) {
    go func() {
        contador[clave] = valor
    }()
}
""",
      "Varias goroutines escriben en el mapa compartido contador sin mutex ni canal de sincronización; esto produce una condición de carrera y en Go puede causar un panic fatal."),
    S("train_race_04", "train", "pos", "race_condition", "javascript", "async_read_modify_write",
      "Async read-modify-write race on a counter",
      """
async function incrementarContador() {
  const actual = await leerContador();
  await new Promise(resolve => setTimeout(resolve, 20));
  await guardarContador(actual + 1);
}
""",
      "La secuencia asíncrona lee el contador, espera y luego escribe el valor incrementado sin exclusión mutua, de modo que invocaciones concurrentes pueden perder incrementos."),
    S("train_cmd_01", "train", "pos", "command_injection", "python", "os_system_concat",
      "OS command injection via os.system string concatenation",
      """
def diagnosticar(host):
    os.system("ping -c 1 " + host)
""",
      "El parámetro host se concatena en una orden ejecutada por os.system a través del shell, permitiendo inyectar metacaracteres como ; o && para ejecutar comandos arbitrarios."),
    S("train_cmd_02", "train", "pos", "command_injection", "javascript", "child_process_exec_template",
      "Command injection in child_process.exec with concatenated directory",
      """
const { exec } = require('child_process');
app.get('/listar', (req, res) => {
  exec('ls -la ' + req.query.carpeta, (err, stdout) => res.send(stdout));
});
""",
      "child_process.exec ejecuta la orden en un shell y concatena req.query.carpeta sin escapar, por lo que una entrada como ; cat /etc/passwd ejecuta comandos adicionales."),
    S("train_cmd_03", "train", "pos", "command_injection", "python", "subprocess_shell_true_fstring",
      "Command injection via subprocess.run with shell=True",
      """
def convertir(archivo):
    comando = f"convert {archivo} salida.png"
    subprocess.run(comando, shell=True, check=True)
""",
      "Se usa subprocess.run con shell=True y un comando formado por f-string a partir de archivo, lo que interpreta metacaracteres del shell e introduce ejecución de comandos arbitrarios."),
    S("train_cmd_04", "train", "pos", "command_injection", "java", "runtime_exec_concat",
      "Command injection through Runtime.exec with concatenated filename",
      """
public void generarMiniatura(String nombreArchivo) throws IOException {
    Runtime.getRuntime().exec("convert " + nombreArchivo + " miniatura.png");
}
""",
      "Runtime.exec recibe una única cadena construida con el nombre de archivo no confiable, lo que permite inyectar argumentos o comandos adicionales en el proceso lanzado."),
    S("train_xss_01", "train", "pos", "xss", "python", "flask_render_template_string_concat",
      "Reflected XSS via render_template_string with concatenated user input",
      """
@app.route('/saludo')
def saludo():
    nombre = request.args.get('nombre', '')
    return render_template_string('<h1>Hola ' + nombre + '</h1>')
""",
      "El parámetro nombre se incorpora a una plantilla renderizada por Flask sin escape, habilitando XSS reflejado cuando el atacante envía etiquetas HTML o JavaScript."),
    S("train_xss_02", "train", "pos", "xss", "javascript", "innerhtml_assignment",
      "DOM-based XSS via innerHTML assignment",
      """
function mostrarComentario(comentario) {
  document.getElementById('caja').innerHTML = comentario;
}
""",
      "Se asigna directamente contenido controlado por el usuario a innerHTML, por lo que el navegador interpreta etiquetas y scripts maliciosos y ejecuta XSS en el DOM."),
    S("train_xss_03", "train", "pos", "xss", "php", "echo_query_param",
      "Reflected XSS echoing unsanitized query parameter in PHP",
      """
<?php
$consulta = $_GET['q'] ?? '';
echo "<div class='resultado'>Resultados para: " . $consulta . "</div>";
?>
""",
      "El parámetro q se imprime directamente en el HTML sin htmlspecialchars ni escape de contexto, permitiendo inyectar HTML y JavaScript en la respuesta."),
    S("train_deser_01", "train", "pos", "insecure_deserialization", "python", "pickle_loads_input",
      "Insecure deserialization of untrusted data with pickle.loads",
      """
import pickle
def cargar_sesion(datos):
    return pickle.loads(base64.b64decode(datos))
""",
      "pickle.loads deserializa datos controlados por el usuario y puede ejecutar código arbitrario durante la reconstrucción de objetos, lo que constituye deserialización insegura."),
    S("train_deser_02", "train", "pos", "insecure_deserialization", "python", "yaml_load_unsafe_loader",
      "Unsafe YAML deserialization with yaml.Loader",
      """
import yaml
def leer_configuracion(texto):
    return yaml.load(texto, Loader=yaml.Loader)
""",
      "yaml.load con Loader=yaml.Loader permite construir objetos Python arbitrarios a partir del documento YAML, habilitando ejecución de código si el texto no es confiable."),
    S("train_deser_03", "train", "pos", "insecure_deserialization", "java", "objectinputstream_readobject",
      "Insecure Java deserialization via ObjectInputStream.readObject",
      """
public Object recuperar(byte[] datos) throws Exception {
    try (ObjectInputStream entrada = new ObjectInputStream(new ByteArrayInputStream(datos))) {
        return entrada.readObject();
    }
}
""",
      "ObjectInputStream.readObject deserializa bytes externos sin lista de clases permitidas, permitiendo ataques de deserialización con cadenas de gadgets que ejecutan código."),
    S("train_crypto_01", "train", "pos", "weak_crypto", "python", "md5_password_hash",
      "Weak MD5 password hashing",
      """
def hash_password(password):
    sal = os.urandom(8)
    return hashlib.md5(sal + password.encode()).hexdigest()
""",
      "Se utiliza MD5 para almacenar contraseñas; es un algoritmo de hash rápido y criptográficamente roto, vulnerable a ataques de fuerza bruta y colisiones."),
    S("train_crypto_02", "train", "pos", "weak_crypto", "java", "md5_messagedigest",
      "Weak MD5 digest used for signing values",
      """
public String firmar(String valor) throws Exception {
    MessageDigest md = MessageDigest.getInstance("MD5");
    return new BigInteger(1, md.digest(valor.getBytes())).toString(16);
}
""",
      "MessageDigest con algoritmo MD5 produce una firma débil y predecible, inadecuada para integridad o autenticación frente a ataques de colisión y fuerza bruta."),
    S("train_crypto_03", "train", "pos", "weak_crypto", "javascript", "md5_static_salt",
      "Weak MD5 password fingerprint with hardcoded static salt",
      """
const crypto = require('crypto');
function huellaPassword(password) {
  return crypto.createHash('md5').update(password + 'sal_fija').digest('hex');
}
""",
      "La contraseña se protege con MD5 y una sal fija incrustada en el código; MD5 no es resistente a fuerza bruta y la sal compartida permite ataques con tablas precomputadas."),
    # ---------------- Easy negatives (safe, no vulnerability vocabulary) ----------------
    S("train_easy_01", "train", "easy_neg", "none", "python", "list_average",
      "Pure arithmetic mean of a list of numbers",
      """
def promedio(valores):
    if not valores:
        return 0.0
    return sum(valores) / len(valores)
""",
      "La función calcula correctamente el promedio aritmético de una lista de números y maneja la lista vacía sin riesgo de seguridad."),
    S("train_easy_02", "train", "easy_neg", "none", "javascript", "array_sort_by_age",
      "Sorting an array of people by age",
      """
function ordenarPorEdad(personas) {
  return [...personas].sort((a, b) => a.edad - b.edad);
}
""",
      "El código ordena una copia del arreglo por la propiedad edad usando una función comparadora pura, sin efectos secundarios ni exposición de datos sensibles."),
    S("train_easy_03", "train", "easy_neg", "none", "go", "slice_sum",
      "Iterative sum over a slice of integers",
      """
func sumar(valores []int) int {
    total := 0
    for _, valor := range valores {
        total += valor
    }
    return total
}
""",
      "La función recorre un slice de enteros y devuelve su suma de forma iterativa; la operación es aritmética y no implica entrada externa peligrosa."),
    S("train_easy_04", "train", "easy_neg", "none", "java", "rectangle_area_class",
      "Simple immutable rectangle area computation",
      """
public final class Rectangulo {
    private final double ancho;
    private final double alto;
    public Rectangulo(double ancho, double alto) {
        this.ancho = ancho;
        this.alto = alto;
    }
    public double area() {
        return ancho * alto;
    }
}
""",
      "La clase modela un rectángulo inmutable y calcula su área multiplicando ancho por alto; es una operación geométrica sin implicaciones de seguridad."),
    S("train_easy_05", "train", "easy_neg", "none", "python", "fibonacci_iterative",
      "Iterative Fibonacci sequence computation",
      """
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
      "La función genera el n-ésimo número de Fibonacci de forma iterativa con variables locales, sin interacción con redes, archivos ni entradas no confiables."),
    S("train_easy_06", "train", "easy_neg", "none", "javascript", "unique_colors",
      "Deduplicating an array of color names",
      """
function coloresUnicos(colores) {
  return Array.from(new Set(colores.map(c => c.trim().toLowerCase())));
}
""",
      "El código normaliza y deduplica nombres de colores usando un Set; es una transformación de datos benigna sin riesgo de seguridad."),
    S("train_easy_07", "train", "easy_neg", "none", "python", "celsius_to_fahrenheit",
      "Celsius to Fahrenheit unit conversion",
      """
def celsius_a_fahrenheit(grados_c):
    return grados_c * 9.0 / 5.0 + 32.0
""",
      "La función aplica la fórmula matemática de conversión de temperatura entre Celsius y Fahrenheit y no presenta comportamiento peligroso."),
    S("train_easy_08", "train", "easy_neg", "none", "java", "clamp_integer",
      "Clamping an integer into a closed interval",
      """
public static int limitar(int valor, int minimo, int maximo) {
    return Math.max(minimo, Math.min(maximo, valor));
}
""",
      "El método restringe un entero al intervalo [minimo, maximo] con operaciones aritméticas simples; no hay ejecución de código ni acceso a recursos."),
    # ---------------- Hard negatives (safe code resembling vulnerable constructs) ----------------
    S("train_hard_sqli_01", "train", "hard_neg", "sqli", "python", "sqlite_parameterized_query",
      "Parameterized SQLite query using placeholders (hard negative)",
      """
def buscar_usuario(conn, nombre):
    cursor = conn.cursor()
    cursor.execute("SELECT id, nombre FROM usuarios WHERE nombre = ?", (nombre,))
    return cursor.fetchone()
""",
      "La consulta usa el marcador de posición ? y pasa nombre como parámetro separado, por lo que el valor nunca se interpreta como SQL y la consulta es segura."),
    S("train_hard_sqli_02", "train", "hard_neg", "sqli", "javascript", "mysql_parameterized_query",
      "Parameterized mysql query with positional placeholder (hard negative)",
      """
app.get('/usuario', (req, res) => {
  const sql = 'SELECT id, email FROM usuarios WHERE email = ?';
  conexion.execute(sql, [req.query.email], (err, filas) => res.json(filas));
});
""",
      "El query se ejecuta con el placeholder ? y el arreglo de parámetros [req.query.email]; el driver mysql escapa el valor, por lo que no existe inyección SQL."),
    S("train_hard_ssrf_01", "train", "hard_neg", "ssrf", "python", "urlparse_allowlist",
      "SSRF-safe URL fetch with scheme and hostname allowlist (hard negative)",
      """
from urllib.parse import urlparse
ALLOWED = {"api.ejemplo.com", "cdn.ejemplo.com"}
def obtener_avatar(url_remota):
    partes = urlparse(url_remota)
    if partes.scheme != "https" or partes.hostname not in ALLOWED:
        raise ValueError("URL no permitida")
    return requests.get(url_remota, timeout=5, allow_redirects=False).content
""",
      "La función valida el esquema y restringe el host a una lista de permitidos antes de la petición, además desactiva redirecciones; el uso de requests.get es seguro en este contexto."),
    S("train_hard_path_01", "train", "hard_neg", "path_traversal", "python", "pathlib_resolve_relative_to",
      "Path-safe file read using Path.resolve containment check (hard negative)",
      """
from pathlib import Path
BASE = Path('/srv/documentos').resolve()
def leer_documento(nombre):
    ruta = (BASE / nombre).resolve()
    if BASE not in ruta.parents:
        raise ValueError('ruta fuera del directorio permitido')
    return ruta.read_text(encoding='utf-8')
""",
      "La ruta se resuelve y se verifica que esté contenida dentro del directorio base antes de leer; cualquier intento de traversal con ../ lanza una excepción y no accede al archivo."),
    S("train_hard_cmd_01", "train", "hard_neg", "command_injection", "python", "subprocess_list_allowlist",
      "Safe subprocess call with argument list, shell=False and host allowlist (hard negative)",
      """
import re, subprocess
def diagnosticar(host):
    if not re.fullmatch(r'[a-zA-Z0-9.-]{1,253}', host):
        raise ValueError('host inválido')
    return subprocess.run(['ping', '-c', '1', host], shell=False, capture_output=True, text=True)
""",
      "El comando se ejecuta con una lista de argumentos y shell=False, y el host se valida con una expresión regular estricta; no hay interpretación de metacaracteres del shell."),
    S("train_hard_race_01", "train", "hard_neg", "race_condition", "python", "threading_lock_balance",
      "Thread-safe account withdrawal protected by threading.Lock (hard negative)",
      """
import threading
bloqueo = threading.Lock()
def retirar(cuenta, monto):
    with bloqueo:
        if cuenta['saldo'] >= monto:
            cuenta['saldo'] -= monto
""",
      "La comprobación y actualización del saldo se realizan dentro de un bloqueo mutuo, por lo que no existe lectura-escritura concurrente ni pérdida de actualizaciones."),
    S("train_hard_race_02", "train", "hard_neg", "race_condition", "go", "mutex_map_registration",
      "Concurrent map updates serialized with sync.Mutex (hard negative)",
      """
var mu sync.Mutex
func registrar(clave string, valor int) {
    mu.Lock()
    defer mu.Unlock()
    contador[clave] = valor
}
""",
      "El acceso al mapa compartido contador está protegido por mu.Lock y defer mu.Unlock, evitando escrituras concurrentes y condiciones de carrera entre goroutines."),
    S("train_hard_xss_01", "train", "hard_neg", "xss", "python", "markupsafe_escape",
      "HTML-escaped interpolation using markupsafe.escape (hard negative)",
      """
from markupsafe import escape
@app.route('/saludo')
def saludo():
    nombre = escape(request.args.get('nombre', ''))
    return f'<h1>Hola {nombre}</h1>'
""",
      "El valor de nombre se pasa por markupsafe.escape antes de construir el HTML, neutralizando caracteres especiales y evitando ejecución de HTML o JavaScript."),
    S("train_hard_deser_01", "train", "hard_neg", "insecure_deserialization", "python", "json_loads_schema_check",
      "Safe JSON parsing with structural validation (hard negative)",
      """
import json
def importar_configuracion(texto):
    datos = json.loads(texto)
    if not isinstance(datos, dict) or not isinstance(datos.get("nombre"), str):
        raise ValueError("configuración inválida")
    return {"nombre": datos["nombre"]}
""",
      "Se usa json.loads, que solo produce tipos de datos JSON sin ejecución de código, y además se valida el tipo del campo nombre antes de devolverlo; el parseo es seguro."),
    S("train_hard_cmd_02", "train", "hard_neg", "command_injection", "javascript", "execfile_no_shell",
      "Safe Node.js execFile call without shell interpolation (hard negative)",
      """
const { execFile } = require('child_process');
function listarCarpeta(carpeta) {
  if (!/^[a-zA-Z0-9_-]+$/.test(carpeta)) {
    throw new Error('carpeta inválida');
  }
  return new Promise((resolve, reject) => {
    execFile('ls', ['-la', carpeta], (err, stdout) => err ? reject(err) : resolve(stdout));
  });
}
""",
      "execFile ejecuta ls directamente sin shell y recibe la carpeta validada por una expresión regular como argumento independiente, impidiendo inyección de comandos."),
]

VAL = [
    # ---------------- Positive validation archetypes (disjoint idioms) ----------------
    S("val_sqli_01", "val", "pos", "sqli", "php", "pdo_query_interpolation",
      "SQL injection via PHP PDO query with interpolated LIKE clause",
      """
<?php
$busqueda = $_POST['q'];
$stmt = $pdo->query("SELECT nombre, precio FROM productos WHERE nombre LIKE '%{$busqueda}%'");
$filas = $stmt->fetchAll(PDO::FETCH_ASSOC);
?>
""",
      "La consulta se ejecuta con PDO::query incorporando $busqueda directamente entre comillas, por lo que la entrada influye en la sintaxis SQL y permite inyección."),
    S("val_sqli_02", "val", "pos", "sqli", "go", "database_sql_sprintf",
      "SQL injection through fmt.Sprintf in Go database/sql query",
      """
func buscarPorCodigo(db *sql.DB, codigo string) (*sql.Row, error) {
    consulta := fmt.Sprintf("SELECT id, nombre FROM articulos WHERE codigo = '%s'", codigo)
    return db.QueryRow(consulta), nil
}
""",
      "fmt.Sprintf inserta el código en la sentencia SQL y db.QueryRow la ejecuta sin parámetros, permitiendo que comillas y operadores introducidos alteren la consulta."),
    S("val_sqli_03", "val", "pos", "sqli", "javascript", "pg_template_literal",
      "SQL injection in node-postgres query using a template literal",
      """
const { Pool } = require('pg');
const pool = new Pool();
async function obtenerPedidos(idCliente) {
  const resultado = await pool.query(`SELECT * FROM pedidos WHERE cliente_id = ${idCliente}`);
  return resultado.rows;
}
""",
      "pool.query recibe una cadena construida con template literal e idCliente sin parametrizar; un atacante puede inyectar predicados adicionales o uniones en la consulta."),
    S("val_sqli_04", "val", "pos", "sqli", "ruby", "activerecord_string_where",
      "SQL injection via ActiveRecord where string interpolation",
      """
def buscar_por_correo(correo)
  Usuario.where("correo = '#{correo}'").first
end
""",
      "La cláusula where se forma interpolando correo dentro de una cadena SQL, de modo que una entrada manipulada rompe el literal y permite inyección en ActiveRecord."),
    S("val_ssrf_01", "val", "pos", "ssrf", "python", "urllib_urlopen_direct",
      "SSRF through urllib.request.urlopen on user-supplied URL",
      """
from urllib.request import urlopen
def obtener_metadatos(url_documento):
    with urlopen(url_documento, timeout=8) as respuesta:
        return respuesta.read().decode('utf-8')
""",
      "urlopen solicita el documento al destino indicado por url_documento sin validar el host, permitiendo que el servidor consulte recursos internos o esquemas no previstos."),
    S("val_ssrf_02", "val", "pos", "ssrf", "java", "httpclient_direct_uri",
      "SSRF via java.net.http.HttpClient request to arbitrary URI",
      """
public String consultarEstado(String destino) throws Exception {
    HttpClient cliente = HttpClient.newHttpClient();
    HttpRequest peticion = HttpRequest.newBuilder(URI.create(destino)).GET().build();
    return cliente.send(peticion, HttpResponse.BodyHandlers.ofString()).body();
}
""",
      "El cliente HTTP envía una petición GET al URI recibido sin política de destinos, habilitando SSRF hacia la red interna y servicios de metadatos."),
    S("val_ssrf_03", "val", "pos", "ssrf", "javascript", "undici_request_direct",
      "SSRF from undici.request with unvalidated URL",
      """
const { request } = require('undici');
async function obtenerIcono(iconUrl) {
  const { body } = await request(iconUrl);
  return body.text();
}
""",
      "undici.request realiza la petición al valor iconUrl sin comprobar esquema ni host, por lo que un atacante puede forzar al servidor a contactar direcciones arbitrarias."),
    S("val_ssrf_04", "val", "pos", "ssrf", "php", "file_get_contents_url",
      "SSRF via file_get_contents on user-provided URL",
      """
<?php
$destino = $_GET['enlace'] ?? '';
$contenido = file_get_contents($destino);
echo substr($contenido, 0, 200);
?>
""",
      "file_get_contents acepta URLs y $destino proviene directamente de la petición, permitiendo SSRF e incluso lectura de recursos locales si se habilitan wrappers peligrosos."),
    S("val_path_01", "val", "pos", "path_traversal", "ruby", "file_join_direct",
      "Path traversal via File.join and File.read in Ruby",
      """
def descargar_documento(nombre)
  ruta = File.join('/mnt/archivos', nombre)
  File.read(ruta)
end
""",
      "File.join con nombre no impide segmentos ../ ni rutas absolutas, por lo que File.read puede abrir archivos fuera de /mnt/archivos."),
    S("val_path_02", "val", "pos", "path_traversal", "javascript", "fs_create_read_stream_resolve",
      "Path traversal via fs.createReadStream(path.resolve(...))",
      """
const fs = require('fs');
const path = require('path');
function abrirAdjunto(archivo) {
  const destino = path.resolve('/home/servidor/adjuntos', archivo);
  return fs.createReadStream(destino);
}
""",
      "path.resolve normaliza la ruta pero no verifica que permanezca dentro de /home/servidor/adjuntos; un archivo con ../ permite transmitir archivos arbitrarios."),
    S("val_path_03", "val", "pos", "path_traversal", "c", "snprintf_fopen_concat",
      "Path traversal using snprintf and fopen with unsanitized name",
      """
void leer_archivo(const char *nombre) {
    char ruta[512];
    snprintf(ruta, sizeof(ruta), "/srv/plantillas/%s", nombre);
    FILE *f = fopen(ruta, "rb");
    if (f) { /* leer contenido */ fclose(f); }
}
""",
      "La ruta se compone con snprintf sin validar nombre; secuencias ../ permiten abrir archivos fuera de /srv/plantillas con fopen."),
    S("val_path_04", "val", "pos", "path_traversal", "python", "open_string_concat",
      "Path traversal through string concatenation in open()",
      """
def obtener_foto(nombre):
    ruta = '/srv/fotos/' + nombre
    with open(ruta, 'rb') as archivo:
        return archivo.read()
""",
      "La ruta se concatena directamente con nombre sin normalizar ni comprobar prefijo, permitiendo leer archivos ajenos al directorio /srv/fotos mediante ../."),
    S("val_race_01", "val", "pos", "race_condition", "java", "files_exists_then_write",
      "TOCTOU race condition between Files.exists and Files.writeString",
      """
public void guardarSiNoExiste(Path destino) throws IOException {
    if (!Files.exists(destino)) {
        Thread.sleep(30);
        Files.writeString(destino, "bloqueo");
    }
}
""",
      "La comprobación Files.exists y la escritura posterior no son atómicas; dos hilos pueden observar ausencia y ambos escribir el archivo, produciendo una condición de carrera."),
    S("val_race_02", "val", "pos", "race_condition", "c", "access_then_fopen",
      "TOCTOU race condition between access() and fopen()",
      """
int crear_archivo(const char *ruta) {
    if (access(ruta, F_OK) != 0) {
        usleep(30000);
        FILE *f = fopen(ruta, "w");
        if (f) { fputs("listo", f); fclose(f); }
        return 1;
    }
    return 0;
}
""",
      "Existe una ventana entre access y fopen donde otro proceso puede crear el archivo; la falta de creación exclusiva permite carreras TOCTOU y sobrescritura."),
    S("val_race_03", "val", "pos", "race_condition", "ruby", "file_exist_check_then_write",
      "Check-then-write race in Ruby file reservation",
      """
def reservar_asiento(ruta)
  unless File.exist?(ruta)
    sleep(0.02)
    File.write(ruta, "ocupado")
  end
end
""",
      "La verificación File.exist? seguida de File.write no es atómica, por lo que dos procesos pueden reservar el mismo asiento simultáneamente."),
    S("val_race_04", "val", "pos", "race_condition", "go", "os_stat_then_writefile",
      "TOCTOU race between os.Stat and os.WriteFile",
      """
func crearMarca(ruta string) error {
    if _, err := os.Stat(ruta); os.IsNotExist(err) {
        time.Sleep(25 * time.Millisecond)
        return os.WriteFile(ruta, []byte("activo"), 0644)
    }
    return nil
}
""",
      "El código comprueba la existencia con os.Stat y luego escribe sin O_EXCL; entre ambas operaciones otro proceso puede crear el archivo y la escritura lo sobrescribe."),
    S("val_cmd_01", "val", "pos", "command_injection", "php", "shell_exec_get",
      "OS command injection via shell_exec with GET parameter",
      """
<?php
$archivo = $_GET['archivo'];
$salida = shell_exec("tar -tf " . $archivo);
echo nl2br(htmlspecialchars($salida));
?>
""",
      "Aunque la salida se escapa para HTML, $archivo se concatena en shell_exec y el shell interpreta metacaracteres, permitiendo ejecutar comandos arbitrarios."),
    S("val_cmd_02", "val", "pos", "command_injection", "ruby", "backticks_interpolation",
      "Command injection via Ruby backticks string interpolation",
      """
def crear_zip(carpeta)
  `zip -r salida.zip #{carpeta}`
end
""",
      "Los backticks ejecutan una orden a través del shell e interpolan carpeta sin escape, permitiendo inyectar ; o $() para ejecutar comandos adicionales."),
    S("val_cmd_03", "val", "pos", "command_injection", "go", "exec_sh_c_concat",
      "Command injection via exec.Command(\"sh\", \"-c\", ...)",
      """
func convertirImagen(nombre string) error {
    cmd := exec.Command("sh", "-c", "convert "+nombre+" salida.jpg")
    return cmd.Run()
}
""",
      "Aunque se usa exec.Command con lista de argumentos, se invoca explícitamente sh -c con la cadena concatenada, por lo que nombre se interpreta como sintaxis del shell."),
    S("val_cmd_04", "val", "pos", "command_injection", "java", "processbuilder_sh_c",
      "Command injection through ProcessBuilder with sh -c and concatenation",
      """
public int ejecutarLimpieza(String ruta) throws Exception {
    ProcessBuilder pb = new ProcessBuilder("/bin/sh", "-c", "rm -rf " + ruta);
    return pb.start().waitFor();
}
""",
      "ProcessBuilder lanza /bin/sh -c con ruta concatenada directamente, permitiendo que un valor como /tmp/x; cat /etc/passwd ejecute órdenes adicionales."),
    S("val_xss_01", "val", "pos", "xss", "java", "servlet_writer_reflected",
      "Reflected XSS via HttpServletResponse writer concatenation",
      """
protected void doGet(HttpServletRequest req, HttpServletResponse resp) throws IOException {
    String comentario = req.getParameter("comentario");
    resp.getWriter().write("<p>Comentario: " + comentario + "</p>");
}
""",
      "El parámetro comentario se escribe directamente en la respuesta HTML sin escape, permitiendo XSS reflejado con etiquetas script."),
    S("val_xss_02", "val", "pos", "xss", "ruby", "html_safe_raw_interpolation",
      "XSS via html_safe on interpolated user message",
      """
def mostrar_mensaje(mensaje)
  "<div class='aviso'>#{mensaje}</div>".html_safe
end
""",
      "La interpolación de mensaje se marca como html_safe sin escapar, por lo que Rails entrega el HTML crudo al navegador y permite ejecutar scripts."),
    S("val_xss_03", "val", "pos", "xss", "javascript", "express_res_send_template",
      "Reflected XSS via Express res.send with interpolated query value",
      """
app.get('/perfil', (req, res) => {
  res.send(`<h1>Bienvenido ${req.query.usuario}</h1>`);
});
""",
      "res.send interpreta la cadena como HTML y req.query.usuario se interpola sin escapar, permitiendo inyectar marcas HTML y JavaScript en la respuesta."),
    S("val_deser_01", "val", "pos", "insecure_deserialization", "php", "php_unserialize_post",
      "Insecure PHP deserialization via unserialize on POST data",
      """
<?php
$objeto = unserialize($_POST['datos']);
echo $objeto->nombre;
?>
""",
      "unserialize sobre datos POST permite instanciar clases arbitrarias y activar métodos mágicos, habilitando ataques de deserialización y ejecución de código."),
    S("val_deser_02", "val", "pos", "insecure_deserialization", "javascript", "node_serialize_unserialize",
      "Insecure deserialization with node-serialize.unserialize",
      """
const serialize = require('node-serialize');
function cargarPerfil(cadena) {
  return serialize.unserialize(cadena);
}
""",
      "node-serialize.unserialize evalúa funciones serializadas incluidas en la cadena, lo que permite ejecución remota de código cuando la entrada no es confiable."),
    S("val_deser_03", "val", "pos", "insecure_deserialization", "python", "dill_loads_untrusted",
      "Insecure deserialization of untrusted bytes with dill.loads",
      """
import base64, dill
def restaurar_objeto(bloque):
    return dill.loads(base64.b64decode(bloque))
""",
      "dill.loads reconstruye objetos Python arbitrarios y ejecuta código embebido durante la carga, por lo que deserializar entrada externa es peligroso."),
    S("val_crypto_01", "val", "pos", "weak_crypto", "python", "sha1_password",
      "Weak SHA-1 password digest",
      """
import hashlib
def guardar_clave(clave):
    return hashlib.sha1(clave.encode('utf-8')).hexdigest()
""",
      "SHA-1 es un algoritmo obsoleto y rápido, inadecuado para almacenar contraseñas porque facilita ataques de fuerza bruta y colisiones."),
    # ---------------- Easy negative validation archetypes ----------------
    S("val_easy_01", "val", "easy_neg", "none", "ruby", "normalize_spaces",
      "Collapse repeated whitespace in a string",
      r"""
def normalizar_espacios(texto)
  texto.strip.gsub(/\s+/, ' ')
end
""",
      "El método elimina espacios extremos y colapsa espacios repetidos en una cadena; es una transformación textual benigna."),
    S("val_easy_02", "val", "easy_neg", "none", "java", "stream_sum",
      "Sum a list of integers with Java streams",
      """
public static int sumaTotal(List<Integer> numeros) {
    return numeros.stream().mapToInt(Integer::intValue).sum();
}
""",
      "El código suma una lista de enteros mediante streams de Java y no interactúa con recursos externos ni entradas peligrosas."),
    S("val_easy_03", "val", "easy_neg", "none", "go", "max_in_slice",
      "Find maximum value in a slice",
      """
func maximo(valores []int) int {
    if len(valores) == 0 { return 0 }
    mayor := valores[0]
    for _, v := range valores[1:] {
        if v > mayor { mayor = v }
    }
    return mayor
}
""",
      "La función recorre un slice para encontrar el valor máximo con lógica aritmética simple y sin efectos adversos de seguridad."),
    S("val_easy_04", "val", "easy_neg", "none", "c", "array_mean",
      "Compute arithmetic mean of a C array",
      """
double promedio(const double *valores, int cantidad) {
    if (cantidad <= 0) return 0.0;
    double suma = 0.0;
    for (int i = 0; i < cantidad; i++) { suma += valores[i]; }
    return suma / cantidad;
}
""",
      "La función calcula el promedio de un arreglo de doubles con un ciclo acotado; es una operación numérica sin riesgo de seguridad."),
    S("val_easy_05", "val", "easy_neg", "none", "python", "title_case_words",
      "Capitalize each word in a sentence",
      """
def capitalizar(frase):
    return ' '.join(palabra.capitalize() for palabra in frase.split())
""",
      "El código divide una frase en palabras y capitaliza cada una; el procesamiento es puramente textual y seguro."),
    S("val_easy_06", "val", "easy_neg", "none", "javascript", "date_parts",
      "Extract year, month and day from a Date object",
      """
function partesFecha(fecha) {
  return {
    anio: fecha.getFullYear(),
    mes: fecha.getMonth() + 1,
    dia: fecha.getDate()
  };
}
""",
      "La función lee propiedades estándar de un objeto Date y construye un objeto con año, mes y día, sin acceder a datos sensibles."),
    S("val_easy_07", "val", "easy_neg", "none", "java", "count_vowels",
      "Count vowels in a lowercase string",
      """
public static int contarVocales(String texto) {
    int total = 0;
    for (char c : texto.toCharArray()) {
        if ("aeiou".indexOf(c) >= 0) total++;
    }
    return total;
}
""",
      "El método cuenta vocales recorriendo los caracteres del texto; es un algoritmo elemental sin implicaciones de seguridad."),
    S("val_easy_08", "val", "easy_neg", "none", "ruby", "reverse_array",
      "Reverse an array of numbers",
      """
def revertir(valores)
  valores.reverse
end
""",
      "La función devuelve una copia invertida de un arreglo de números sin modificar recursos externos."),
    S("val_easy_09", "val", "easy_neg", "none", "go", "is_even",
      "Check whether an integer is even",
      """
func esPar(numero int) bool {
    return numero%2 == 0
}
""",
      "La función evalúa el residuo módulo 2 para determinar paridad; es una operación aritmética pura."),
    S("val_easy_10", "val", "easy_neg", "none", "python", "fahrenheit_to_celsius",
      "Fahrenheit to Celsius conversion",
      """
def fahrenheit_a_celsius(grados_f):
    return (grados_f - 32.0) * 5.0 / 9.0
""",
      "El código aplica la fórmula de conversión térmica entre Fahrenheit y Celsius sin acceso a datos externos."),
    # ---------------- Hard negative validation archetypes ----------------
    S("val_hard_sqli_01", "val", "hard_neg", "sqli", "java", "prepared_statement_query",
      "JDBC PreparedStatement with bound parameter (hard negative)",
      """
public Usuario buscar(String correo) throws SQLException {
    String sql = "SELECT id, nombre FROM usuarios WHERE correo = ?";
    try (PreparedStatement ps = conexion.prepareStatement(sql)) {
        ps.setString(1, correo);
        try (ResultSet rs = ps.executeQuery()) {
            return rs.next() ? mapear(rs) : null;
        }
    }
}
""",
      "La sentencia usa PreparedStatement con el marcador ? y asigna correo mediante setString, por lo que el valor se envía separado de la consulta y la inyección SQL no es posible."),
    S("val_hard_sqli_02", "val", "hard_neg", "sqli", "go", "database_sql_placeholder",
      "Go database/sql query with $1 placeholder (hard negative)",
      """
func buscarArticulo(db *sql.DB, codigo string) (*sql.Row, error) {
    consulta := "SELECT id, nombre FROM articulos WHERE codigo = $1"
    return db.QueryRow(consulta, codigo), nil
}
""",
      "La consulta utiliza el marcador posicional $1 y db.QueryRow recibe codigo como argumento separado; el driver parametriza el valor y previene inyección."),
    S("val_hard_sqli_03", "val", "hard_neg", "sqli", "php", "pdo_prepare_execute",
      "PHP PDO prepared statement with LIKE binding (hard negative)",
      """
<?php
$stmt = $pdo->prepare("SELECT nombre, precio FROM productos WHERE nombre LIKE ?");
$stmt->execute(['%' . $_POST['q'] . '%']);
$filas = $stmt->fetchAll(PDO::FETCH_ASSOC);
?>
""",
      "La consulta se prepara con el marcador ? y el valor se envía en execute como arreglo; PDO lo trata como dato y no como SQL, aunque se usen comodines del LIKE."),
    S("val_hard_ssrf_01", "val", "hard_neg", "ssrf", "javascript", "url_allowlist_manual_redirect",
      "SSRF-safe fetch with URL origin allowlist and manual redirects (hard negative)",
      """
const ALLOWED_ORIGINS = new Set(['https://api.ejemplo.com', 'https://cdn.ejemplo.com']);
async function obtenerIcono(iconUrl) {
  const parsed = new URL(iconUrl);
  if (parsed.protocol !== 'https:' || !ALLOWED_ORIGINS.has(parsed.origin)) {
    throw new Error('destino no permitido');
  }
  const resp = await fetch(parsed.toString(), { redirect: 'manual' });
  return resp.text();
}
""",
      "La función analiza la URL con new URL, exige https y un origen de la lista permitida, y desactiva redirecciones automáticas; la petición posterior es segura frente a SSRF."),
    S("val_hard_ssrf_02", "val", "hard_neg", "ssrf", "python", "urlparse_host_allowlist",
      "SSRF-safe urlopen with hostname allowlist (hard negative)",
      """
from urllib.parse import urlparse
from urllib.request import urlopen
ALLOWED_HOSTS = {"maps.ejemplo.org", "static.ejemplo.org"}
def obtener_metadatos(url_documento):
    partes = urlparse(url_documento)
    if partes.scheme != "https" or partes.hostname not in ALLOWED_HOSTS:
        raise ValueError("destino no permitido")
    with urlopen(url_documento, timeout=8) as respuesta:
        return respuesta.read().decode("utf-8")
""",
      "Aunque se usa urlopen sobre una URL externa, primero se valida el esquema https y que el hostname pertenezca a ALLOWED_HOSTS, bloqueando destinos internos."),
    S("val_hard_path_01", "val", "hard_neg", "path_traversal", "java", "paths_normalize_startswith",
      "Path-safe read with Paths.normalize and base prefix check (hard negative)",
      """
public String leerDocumento(String nombre) throws IOException {
    Path base = Paths.get("/srv/documentos").toRealPath();
    Path destino = base.resolve(nombre).normalize();
    if (!destino.startsWith(base)) {
        throw new SecurityException("ruta no permitida");
    }
    return Files.readString(destino);
}
""",
      "La ruta se resuelve, se normaliza y se verifica que empiece con el directorio base real antes de leer; las secuencias ../ que escapan lanzan SecurityException."),
    S("val_hard_path_02", "val", "hard_neg", "path_traversal", "ruby", "expand_path_start_with",
      "Path-safe file read with File.expand_path and start_with? (hard negative)",
      """
BASE_DIR = File.expand_path('/mnt/archivos')
def descargar_documento(nombre)
  ruta = File.expand_path(File.join(BASE_DIR, nombre))
  raise 'ruta fuera de base' unless ruta.start_with?(BASE_DIR + File::SEPARATOR)
  File.read(ruta)
end
""",
      "File.expand_path resuelve la ruta y la comprobación start_with? exige el prefijo del directorio base con separador, impidiendo leer archivos fuera de BASE_DIR."),
    S("val_hard_path_03", "val", "hard_neg", "path_traversal", "go", "clean_hasprefix_check",
      "Path-safe handler using filepath.Clean and strings.HasPrefix (hard negative)",
      """
func servirDocumento(w http.ResponseWriter, r *http.Request) {
    base := "/datos/publicos"
    nombre := r.URL.Query().Get("archivo")
    ruta := filepath.Clean(filepath.Join(base, nombre))
    if ruta != base && !strings.HasPrefix(ruta, base+string(os.PathSeparator)) {
        http.Error(w, "ruta no permitida", http.StatusBadRequest)
        return
    }
    contenido, _ := os.ReadFile(ruta)
    w.Write(contenido)
}
""",
      "La ruta se limpia con filepath.Clean y se verifica que permanezca dentro de base mediante strings.HasPrefix con separador; las rutas con ../ se rechazan."),
    S("val_hard_cmd_01", "val", "hard_neg", "command_injection", "ruby", "open3_array_allowlist",
      "Safe Open3.capture2 argument array with filename allowlist (hard negative)",
      """
require 'open3'
def convertir(nombre)
  raise 'nombre inválido' unless nombre.match?(/\\A[a-zA-Z0-9._-]+\\z/)
  stdout, status = Open3.capture2('identify', nombre)
  status.success? ? stdout : ''
end
""",
      "Open3.capture2 recibe argumentos separados sin pasar por el shell y nombre se valida con una expresión regular, por lo que no es posible inyectar comandos."),
    S("val_hard_cmd_02", "val", "hard_neg", "command_injection", "go", "exec_command_array_regex",
      "Safe exec.Command argument list with regexp validation (hard negative)",
      """
func convertirImagen(nombre string) ([]byte, error) {
    if !regexp.MustCompile(`^[a-zA-Z0-9._-]+$`).MatchString(nombre) {
        return nil, errors.New("nombre inválido")
    }
    return exec.Command("identify", nombre).Output()
}
""",
      "exec.Command invoca directamente identify sin shell y el nombre se valida con regexp, por lo que los metacaracteres son imposibles y no hay inyección de comandos."),
    S("val_hard_race_01", "val", "hard_neg", "race_condition", "java", "files_create_file_atomic",
      "Atomic file reservation with Files.createFile (hard negative)",
      """
public boolean guardarSiNoExiste(Path destino) throws IOException {
    try {
        Files.createFile(destino);
        Files.writeString(destino, "bloqueo");
        return true;
    } catch (FileAlreadyExistsException e) {
        return false;
    }
}
""",
      "Files.createFile crea el archivo de forma atómica y lanza FileAlreadyExistsException si otro proceso ganó la carrera; la reserva no depende de una comprobación previa."),
    S("val_hard_race_02", "val", "hard_neg", "race_condition", "c", "open_o_excl_atomic",
      "Atomic exclusive file creation with open(O_CREAT | O_EXCL) (hard negative)",
      """
int crear_archivo(const char *ruta) {
    int fd = open(ruta, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) { return 0; }
    write(fd, "listo", 5);
    close(fd);
    return 1;
}
""",
      "La bandera O_CREAT | O_EXCL hace que open falle si el archivo ya existe, garantizando creación atómica y evitando la condición de carrera TOCTOU."),
    S("val_hard_xss_01", "val", "hard_neg", "xss", "ruby", "cgi_escape_html",
      "HTML-escaped interpolation with CGI.escapeHTML (hard negative)",
      """
require 'cgi'
def mostrar_mensaje(mensaje)
  "<div class='aviso'>#{CGI.escapeHTML(mensaje.to_s)}</div>"
end
""",
      "El mensaje se escapa con CGI.escapeHTML antes de interpolarse en el HTML, convirtiendo caracteres especiales en entidades y bloqueando XSS."),
    S("val_hard_deser_01", "val", "hard_neg", "insecure_deserialization", "php", "json_decode_validated",
      "Safe json_decode with type validation and HTML escaping (hard negative)",
      """
<?php
$datos = json_decode($_POST['datos'], true, 4, JSON_THROW_ON_ERROR);
if (!is_array($datos) || !is_string($datos['nombre'] ?? null)) {
    throw new InvalidArgumentException('datos inválidos');
}
echo htmlspecialchars($datos['nombre']);
?>
""",
      "json_decode solo produce estructuras JSON sin instanciar objetos, se valida el tipo del campo nombre y la salida se escapa con htmlspecialchars; no hay deserialización insegura."),
    S("val_hard_deser_02", "val", "hard_neg", "insecure_deserialization", "python", "yaml_safe_load",
      "Safe YAML parsing with yaml.safe_load (hard negative)",
      """
import yaml
def leer_configuracion(texto):
    datos = yaml.safe_load(texto)
    if not isinstance(datos, dict):
        raise ValueError("configuración inválida")
    return datos
""",
      "yaml.safe_load únicamente construye tipos básicos de YAML y no permite invocar constructores arbitrarios, a diferencia de yaml.Loader."),
]


def validate(pool, split):
    ids = set()
    codes = set()
    for row in pool:
        assert row["split"] == split
        assert row["seed_id"] not in ids, f"duplicate seed_id {row['seed_id']}"
        ids.add(row["seed_id"])
        norm = " ".join(row["code"].split())
        assert norm not in codes, f"duplicate code in {row['seed_id']}"
        codes.add(norm)
        assert row["ground_truth"] == row["expected_estado"]
        parsed = json.loads(row["canonical_response"])
        assert parsed["estado"] == row["ground_truth"]
        assert parsed["motivo"] == row["canonical_motivo"]
        assert len(row["canonical_motivo"].split()) >= 10, row["seed_id"]
    return ids, codes


def main():
    train_ids, train_codes = validate(TRAIN, "train")
    val_ids, val_codes = validate(VAL, "val")
    assert not (train_ids & val_ids), "train/val seed id overlap"
    assert not (train_codes & val_codes), "train/val exact code overlap"
    categories = {"pos", "easy_neg", "hard_neg"}
    for name, pool in (("train", TRAIN), ("val", VAL)):
        present = {c: sum(1 for r in pool if r["category"] == c) for c in categories}
        print(f"{name}: {len(pool)} seeds -> {present}")
        # Required vulnerability families and hard-negative counterparts in train
        if name == "train":
            types = {r["vulnerability_type"] for r in pool if r["category"] == "pos"}
            for required in ("sqli", "ssrf", "path_traversal", "race_condition", "command_injection"):
                assert required in types, f"missing train positive family {required}"
                assert any(r["category"] == "hard_neg" and r["vulnerability_type"] == required for r in pool), required
    for fname, pool in (("train_seeds.jsonl", TRAIN), ("val_seeds.jsonl", VAL)):
        out = HERE / fname
        with out.open("w", encoding="utf-8") as fh:
            for row in pool:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out} ({len(pool)} rows)")


if __name__ == "__main__":
    main()
