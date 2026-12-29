# ntxter: deuda técnica y plan de modificaciones

- **Versión analizada:** rama `dev-upgrade`, commit `ff98a59`, 28 de diciembre de 2026.
- **Alcance:** todo `src/ntxter`, sus tests y los proyectos que lo importan: `inper/core`, `sx_metabolico_2026` e `inper/pending files`. Los proyectos antiguos de `_inper` usan la librería vieja (`ntxter.data.*`) y no dependen de este código.
- **Método:** lectura completa del código y ejecución sobre una copia. No se modificó nada en el repositorio.
- **Marcas:** ✔ = reproducido ejecutando el código. Sin marca = deducido al leerlo.

## 1. Resumen

La base es buena: `eda.py`, `feature_eda.py`, `PandasFramesSafeFactory`, los descriptores y los plots están bien pensados. La deuda se concentra en cinco puntos:

1. **Hay errores que alteran resultados sin avisar.** El sanitizador convierte «Embarazo sin complicaciones» en `embarazo_complicaciones`, `QuantileStratifiedKFold` ignora la semilla y no es un K-Fold, y la comparación de modelos renombra columnas por posición.
2. **Dos módulos de estadística no funcionan en `~/venvs/base`** por cambios en pingouin y scipy.
3. **La suite no protege:** 61 tests pasan, 23 fallan y 2 archivos no cargan. Casi todos los fallos son tests desactualizados.
4. **El paquete no declara sus dependencias:** el código importa al menos 11 bibliotecas que no están en `pyproject.toml`.
5. **La arquitectura hexagonal está a medias:** `core` importa de `ports`, los contratos están repartidos entre ambos y los proyectos importan directamente de `adapters`.

**Por dónde empezar:** fases 0 a 2 del plan (sección 9). No cambian nombres ni resultados válidos y resuelven lo más urgente, salvo los puntos 1 y 2 de la sección 2, que cambian resultados y van en la fase 5.

## 2. Errores que alteran resultados o rompen la ejecución

### Críticos

| # | Dónde | Problema | Consecuencia |
|---|---|---|---|
| 1 | [sanitaze.py:55](../libs/ntxter/src/ntxter/api/data/sanitaze.py#L55) | ✔ `BASE_STR_MAP` elimina `_sin_`, `_con_`, `_o_`, `_y_`, `_a_` | «Embarazo **sin** complicaciones» → `embarazo_complicaciones`; «Hepatitis A o B» → `hepatitis_b`; «Grupo A y B» → `grupo_b`. Invierte o pierde el significado clínico. Lo usa `BaseInitProfiling` de `inper/core` |
| 2 | [QuantileStratifiedKFold.py:156-173](../libs/ntxter/src/ntxter/adapters/mlops/partitioning/QuantileStratifiedKFold.py#L156-L173) | ✔ Ignora `random_state` y `shuffle`; cada fold vuelve a sortear el test | No es reproducible. Con 400 filas y 5 folds, 130 nunca se evaluaron y otras salieron hasta 4 veces |
| 3 | [_multiple_classifier_comparison.py:49-52](../libs/ntxter/src/ntxter/adapters/statistics/_multiple_classifier_comparison.py#L49-L52) | ✔ Si no reconoce los nombres, renombra las columnas por posición, y lo hace sobre el DataFrame de quien llama | Con dos columnas intercambiadas, p pasó de 8.7e-10 a 0.70, solo con un `print`. El uso actual en `to_publish.py` parece llevar el orden correcto |
| 4 | [_multiple_classifier_comparison.py:61](../libs/ntxter/src/ntxter/adapters/statistics/_multiple_classifier_comparison.py#L61) | ✔ Busca `p-unc` y `p-corr`; pingouin 0.6.1 y 0.7.0 los llaman `p_unc` y `p_corr` | `KeyError` en `~/venvs/base` y `~/.venvs/full`. Solo funciona con 0.5.5. Afecta a `to_publish.py` |
| 5 | [statistics/base.py:152](../libs/ntxter/src/ntxter/adapters/statistics/base.py#L152) | ✔ `kstest(x, 'norm', args=(media, std))` falla con scipy 1.18.1 | Todo `StatisticsNormalityPandasDF.compute()` se cae |
| 6 | [statistics/base.py:149-152](../libs/ntxter/src/ntxter/adapters/statistics/base.py#L149-L152) | KS usa la media y la desviación estimadas de la misma muestra | Los p-valores no son válidos (salen demasiado altos). Corresponde la prueba de Lilliefors |
| 7 | [pipeline.py:41](../libs/ntxter/src/ntxter/core/pipelines/pipeline.py#L41), [db_connection.py:119](../libs/ntxter/src/ntxter/adapters/data/db_connection.py#L119), [converters.py:81](../libs/ntxter/src/ntxter/adapters/data/converters.py#L81) | Hay `breakpoint()` en código de librería | Detienen cualquier ejecución que pase por ahí. ✔ el primero |

### Importantes

| # | Dónde | Problema |
|---|---|---|
| 8 | [sklearn_metrics_reporting.py:47](../libs/ntxter/src/ntxter/adapters/mlops/metrics/sklearn_metrics_reporting.py#L47) | ✔ `build()` exige que exista el identificador `0`. Con `"modelo:0"`, o sin reportes, da `KeyError`. Rompe el uso de `models_pipelines_service.py` |
| 9 | [anonimization.py:46-49](../libs/ntxter/src/ntxter/adapters/data/anonimization.py#L46-L49) | ✔ `__post_init__` nunca se ejecuta, porque la clase base no lo define. Acepta una llave de texto y falla después, al calcular el hash |
| 10 | [anonimization.py:57](../libs/ntxter/src/ntxter/adapters/data/anonimization.py#L57) | ✔ Une los elementos con <code>&#124;</code>: `['a\|b','c']` y `['a','b\|c']` producen el mismo hash, así que dos registros distintos pueden coincidir |
| 11 | [metrics_pairwise.py:31](../libs/ntxter/src/ntxter/adapters/statistics/metrics_pairwise.py#L31) | ✔ `MultipleComparison` usa `self.container`, que nunca se crea. No ha podido funcionar |
| 12 | [db_connection.py:31-39](../libs/ntxter/src/ntxter/adapters/data/db_connection.py#L31-L39) | ✔ En SQLite, una consulta de algunas columnas o sin resultados da `ValueError`, porque usa las columnas de la tabla y no las de la consulta |
| 13 | [database.py:42](../libs/ntxter/src/ntxter/core/data/database.py#L42) | ✔ Compara un texto con una lista (`k != uniques`), así que la llave primaria nunca se excluye del `UPDATE` |
| 14 | [db_connection.py:28](../libs/ntxter/src/ntxter/adapters/data/db_connection.py#L28) | ✔ `disconnect()` de SQLite cierra el cursor, no la conexión |
| 15 | [db_connection.py:41-61](../libs/ntxter/src/ntxter/adapters/data/db_connection.py#L41-L61) | Los nombres de tabla y columna se insertan en el SQL sin validar |
| 16 | [isolation_forest_remove_outliers.py:87](../libs/ntxter/src/ntxter/adapters/pipelines/sklearn/isolation_forest_remove_outliers.py#L87) | ✔ Cada `fit` con escalador agrega otra etapa `scaler`. La segunda llamada falla |
| 17 | [types.py:144-148](../libs/ntxter/src/ntxter/core/data/types.py#L144-L148) | ✔ `query=None` es el valor por defecto, pero se rechaza antes de convertirlo en `""`; y `""` lo rechaza pandas. `QueryPandas` no funciona sin filtro |
| 18 | [converter.py:33](../libs/ntxter/src/ntxter/core/data/converter.py#L33) | ✔ `__getattr__` entra en recursión infinita al copiar el objeto |
| 19 | [types.py:67-76](../libs/ntxter/src/ntxter/core/data/types.py#L67-L76) | ✔ `reserve()` reduce `X` e `y`, pero `index` conserva el tamaño original. Reservas sucesivas usan índices de datos distintos |
| 20 | [ports/statistics/base.py:19](../libs/ntxter/src/ntxter/ports/statistics/base.py#L19) | ✔ Asignar `stats` siempre da `TypeError`: valida contra un genérico con parámetros |

## 3. Clases y funciones repetidas

| Repetición | Detalle | Recomendación |
|---|---|---|
| `ClassifierMultipleComparison` y `MultipleComparison` | Mismo algoritmo (Friedman + post-hoc); la segunda no funciona | Conservar la primera y pasarle los parámetros configurables de la segunda |
| `_column_schemas.py`, `column_schemas copy.py` y `DataContract` | Tres sistemas de contratos. ✔ El primero no se puede importar, el segundo es una copia | Conservar `DataContract` (sección 8) |
| `build_table_medians` y `generate_table_medians` | Mismo código; el primero depende de `self.metrics` | Dejar una función; la otra, como alias |
| `PandasFrameSafeFactory` y `PandasFramesSafeFactory` | La primera también acepta listas y diccionarios, sin las validaciones de la segunda | La primera, para un DataFrame; la segunda, para colecciones |
| `StringStreamSafe` y `base_save` | Dos formas de escribir texto; `base_save` sobrescribe sin preguntar | Que los reportes usen `StringStreamSafe` |
| `BaseRegistry`, `BaseMetricsContainter`, `BaseReportMetrics`, `KeyLookup`, `_MigrationServiceFactory` | Cinco registros «nombre → objeto», con errores distintos (`ValueError`, `RegistryError`) | Un solo `Registry[T]` genérico |
| `RegistryDescriptor` y `RegistryFunctionDescriptor` | Dos vistas de solo lectura | Integrarlas en `Registry[T]` |
| `EstimatorProtocol` y `PipelineProtocol` | Repiten `fit` y `predict` | Que el segundo herede del primero |
| `SetterAndGetterType` y `SingleAssignWithType` | Misma validación y mismo mensaje. ✔ Ambos fallan si el tipo es una tupla | Compartir la validación |
| `_validate_dataframe`, `check_list_cols`, `_colunm_names_check` | Tres validaciones de columnas | Una sola función |
| `core/mlops/partitioning/*` | Solo reexporta lo de `ports` | Eliminar al migrar |
| `SklearnMetricsContainer` y `SklearnSingleEstimator` | Dos formas de registrar y calcular métricas | Unificar sobre la segunda, que ya distingue `predict` y `proba` |

**Clases sin duplicado, que conviene conservar como están:** `DataProfiler`, `DataValidator`, `DataDescriber`, `PandasFeatureAnalyzer`, `PandasRedundancySelector`, `PandasFeatureExplorationPipeline`, `MatplotlibAssociationHeatmap`, `PlotSpec`, `PlotResult`, `SklearnFoldsFactory`, `YamlStreamSafe`.

## 4. Métodos poco confiables o fuera de lugar

### Poco confiables

| Método | Problema |
|---|---|
| [`_check_list_str_type`](../libs/ntxter/src/ntxter/core/utils.py#L83) | ✔ `"age"` se convierte en `['a','g','e']`, porque un texto también es iterable |
| [`file_exists`](../libs/ntxter/src/ntxter/core/utils.py#L245) | El nombre engaña: ✔ lanza un error si el archivo **sí** existe y crea la carpeta si no. `DecodeYamlFromFile` de `inper/core` depende de esto con la lógica invertida |
| [`dropna_cols`](../libs/ntxter/src/ntxter/core/utils.py#L117) | ✔ Además de quitar filas, descarta las demás columnas; la documentación no lo dice |
| [`split_ft_cols`](../libs/ntxter/src/ntxter/core/utils.py#L167) | Usa `set`: el orden de las columnas restantes puede cambiar entre ejecuciones |
| [`yes_no_to_num_map`](../libs/ntxter/src/ntxter/core/utils.py#L262) | ✔ Falla con columnas numéricas, y con un valor desconocido da un error poco claro |
| [`binarize_by_zero_ref`](../libs/ntxter/src/ntxter/core/utils.py#L340) | ✔ **Convierte los valores faltantes en 1**. En datos clínicos, crea casos positivos falsos |
| [`ArrayIndexSlice`](../libs/ntxter/src/ntxter/core/base/descriptors.py#L309) | Compara con `>` en lugar de `>=`. ✔ Falla con una lista vacía |
| [`safe_init`](../libs/ntxter/src/ntxter/core/utils.py#L39) | Separa los parámetros desconocidos y casi nadie los revisa: ✔ `n_split=9` y `contaminacion=.4` se ignoran sin aviso |
| [`BasePipelineStage`](../libs/ntxter/src/ntxter/core/data/types.py#L121) | ✔ Si recibe una instancia ya creada, ignora `params` |
| [`PandasFrameColnamesSanitizer.run`](../libs/ntxter/src/ntxter/adapters/data/colnames_sanitizer.py#L100) | ✔ Modifica el DataFrame original. ✔ Puede devolver un nombre vacío. «Glucosa (ayuno)» y «Glucosa (2h)» dan `glucosa`, y juntas producen error |
| [`CommonTypesLoader`](../libs/ntxter/src/ntxter/adapters/data/common_loader.py#L23) | ✔ Un Excel devuelve un diccionario de hojas, no un DataFrame. `manuscript.py` ya depende de ello (`['data']`) |
| [`PandasFrameSafeFactory`](../libs/ntxter/src/ntxter/adapters/data/common_saver.py#L30) | ✔ Ignora opciones como `sep=';'`. ✔ Guardar `.xls` produce en realidad un `.xlsx` |
| [`IsolationForest….predict`](../libs/ntxter/src/ntxter/adapters/pipelines/sklearn/isolation_forest_remove_outliers.py#L44) | Siempre reentrena. Si se usa sobre el conjunto de prueba, aprende de él |
| [`SklearnPipelineContainer.predict` y `validate`](../libs/ntxter/src/ntxter/adapters/pipelines/sklearn/sklearn_pipeline_container.py#L62-L72) | ✔ Vacíos: devuelven `None` |
| [`BaseAnonimizer.key`](../libs/ntxter/src/ntxter/adapters/data/anonimization.py#L15-L25) | ✔ Imprime un mensaje en vez de lanzar un error; la llave sigue accesible en `_key` |
| [`MatplotlibAssociationHeatmap.build`](../libs/ntxter/src/ntxter/adapters/plots/exploration.py#L72) | ✔ Deja las figuras abiertas y acumula memoria en corridas largas |

### Fuera de lugar

| Elemento | Dónde está | Dónde debería estar |
|---|---|---|
| `file_exists`, `folder_exists`, `file_hash` | `core/utils.py` | Adaptador de archivos |
| `yes_no_to_num_map`, `binarize_by_zero_ref`, `dropna_cols` | `core/utils.py` | Adaptador de limpieza con pandas |
| `BASE_CHAR_MAP`, `BASE_STR_MAP`, `BASE_REGEX_MAP` | `api/data/sanitaze.py` | Configuración del sanitizador; la API solo los expone |
| `Bundles.to_pickle` | `core/data/types.py` | Adaptador de persistencia |
| `BaseAnonimizer` | `adapters` | `ports` |
| `_MigrationServiceFactory` y su registro global | `ports/factory` | Capa de aplicación |
| `PandasFeatureExplorationPipeline` | `adapters/pipelines` | Capa de aplicación: coordina otros adaptadores |
| `print` como registro de eventos | Varios módulos | `logging` |

## 5. Errores de la arquitectura hexagonal

La regla es que las dependencias apunten hacia adentro: `api → application → ports → core`, con `adapters` implementando `ports`.

1. **`core` depende de `ports`.** [core/mlops/partitioning](../libs/ntxter/src/ntxter/core/mlops/partitioning/splits.py) importa de `ports`, mientras que `ports` importa de `core` en otros módulos. Las dos capas se necesitan mutuamente.
2. **Los contratos no tienen un lugar definido.** `DataLoader`, `DataSaver`, `BaseDatabase`, `QueryTable`, `BasePipelineContainer`, `BaseRemoveOutliers`, `BaseMetricsContainter` y `BaseDataFrameReport` están en `core`; `BasePlot`, `BaseEstimator`, `BaseFoldFactory`, `StatisticsBase` y `DataSanitizer`, en `ports`.
3. **`core` conoce la infraestructura.** Toca archivos, usa pickle e importa polars solo para anotar tipos, lo que obliga a instalarlo. Aceptar numpy y pandas en `core` es razonable en una librería de análisis; conviene dejarlo por escrito.
4. **Los adaptadores no respetan el contrato que heredan.** `save` es un método de instancia en `DataSaver` y de clase, con otra firma, en las implementaciones. Pasa algo similar en `QueryPandas.exec`, `SklearnPipelineContainer.register` y `execute_query`. No se puede sustituir uno por otro, que es el objetivo de un puerto.
5. **Adaptadores sin puerto:** `ClassifierMultipleComparison`, `PandasFrameColnamesSanitizer`, `DataProfiler`, `DataValidator` y `DataDescriber`.
6. **Falta la capa de aplicación.** Los casos de uso están en `adapters`, y [`OrchestratorCSVToLocalPostgreSQL`](../libs/ntxter/src/ntxter/adapters/services/migration.py#L11) crea su propia conexión en lugar de recibirla.
7. **`DataContract` mezcla dominio y Pandera.** Los datos del contrato no necesitan Pandera; `to_schema()` sí.
8. **La API pública está incompleta.** No expone `SklearnSingleEstimator`, `SklearnFoldsFactory`, `QueryPandas`, `BasePipelineStage` ni las utilidades. Por eso los proyectos importan de `adapters` y `core`, y **cualquier movimiento interno los rompe**.
9. **`BaseEstimator` anuncia pandas y polars, pero la implementación solo acepta numpy.** ✔

## 6. Código viejo y bibliotecas

### Código sin uso, roto o residual

| Elemento | Estado |
|---|---|
| `ports/data/column_schemas copy.py` | Copia; no se puede importar por el espacio en el nombre, pero **se incluye en el paquete** ✔ |
| `ports/data/_column_schemas.py` | ✔ No se puede importar: usa constantes que no existen (`CONTINUOUS`, `INTEGER`, `BOOLEAN`, `MIXED_DATE`) |
| `api/data/migration.py` | ✔ No se puede importar: `CSVToLocalPostgreSQL` ya no existe |
| `PandasTidyLevelFrame` | Su validación nunca se ejecuta. `manuscript.py` y `_manuscript.py` la importan sin usarla: **si se borra, dejan de cargar** |
| `metrics_pairwise.py` | ✔ No funciona |
| `get_table_names` (PostgreSQL) | Tiene `breakpoint()` y devuelve `1` |
| `DeprecationWarning("Quizá no sea necesario")` | No emite ningún aviso; solo crea el objeto |
| Importaciones sin uso | `curses.meta` ([estimator.py:1](../libs/ntxter/src/ntxter/adapters/mlops/estimator.py#L1), **impide importar el módulo en Windows**), `stat`, `ast.pattern`, `jarque_bera`, `TypedDict` y otras |
| `random_name_4213/` y `erase_tmp.CSV` | Carpeta vacía en la raíz; archivo que `test_loaders.py` crea y no borra |

**Referencias rotas en tus proyectos** (nombres que ntxter ya no tiene):
- `to_publish.py:197` usa `utils.path_check`. `save_plk` fallará con `AttributeError`.
- `pending files/base_migration.py` importa `InitialProfiler` y `MarkdownSafe`; además tiene un error de sintaxis.

### Dependencias

| Biblioteca | Situación | Acción |
|---|---|---|
| numpy, pandas, scikit-learn, scipy, pingouin, pandera, pyyaml, matplotlib, seaborn, python-dotenv, polars | Se importan y **no están declaradas** | Declararlas, o quitar polars |
| tabulate, pyarrow, openpyxl, pyreadstat | Necesarias para Markdown, Parquet, Excel y SPSS; sin declarar | Declararlas como extras |
| pytest-mock | Declarada como dependencia de uso | Moverla a desarrollo, junto con pytest |
| pingouin | Cambió los nombres de sus columnas | Aceptar ambos nombres y fijar un rango |
| scipy | `anderson` dejará de devolver `critical_values` y `significance_level` en 1.19 | Usar el parámetro `method` |
| arfs 3.0.0 | Depende de `pkg_resources`, que está en retirada; su propio aviso pide `setuptools<81` y en `base` está la 81.0.0 | Hacerla opcional y buscar reemplazo: solo se usan unas pocas funciones |
| pandas | `groupby` sin `observed` cambiará de comportamiento | Indicar `observed=True` o `False` |
| `.xls` | Formato obsoleto que además se escribe mal ✔ | Mantener la lectura (requiere `xlrd`) y retirar la escritura |
| sqlalchemy, psycopg | Obligatorias, pero solo las usa la parte de bases de datos | Pasarlas a un extra `db` |

### Empaquetado

- ✔ El paquete instala también una carpeta global `tests`, que puede chocar con la de otros proyectos.
- `pyproject.toml` apunta a un `README.md` que no existe.
- No hay `ntxter/__init__.py`, versión consultable, `py.typed`, configuración de linter, CI ni registro de cambios.
- Los proyectos no declaran ntxter como dependencia; usan la instalación editable, así que **cualquier cambio en la rama les llega de inmediato**.

### Tests

| Causa | Cantidad |
|---|---|
| `DataDescriber.run` ahora exige `profile` y los tests usan la firma anterior | 18 fallos |
| `SklearnMetricsReporting.build` (error 8, es un defecto real) | 2 fallos |
| `compute` devuelve un diccionario y el test espera un DataFrame | 1 fallo |
| `quantiles` ya no recibe `clip_outliers` | 1 fallo |
| Prueba de normalidad: error 5 y dos `breakpoint()` en el propio test | 1 fallo |
| `test_converter.py` y `test_column_schemas.py` prueban nombres que ya no existen | 2 archivos |

Sin tests: bases de datos, sanitizador, `SklearnSingleEstimator`, comparación de modelos, `DataProfiler`, `DataValidator` y `utils`. Además, `test_common_loader.py` contiene una copia de la clase y ninguna prueba.

## 7. Qué implementar o reimplementar

### Reimplementar

1. **Sanitizador:** sin palabras vacías por defecto, sin modificar el original, con resolución de nombres repetidos (`glucosa_ayuno`, `glucosa_2h`) y opción de conservar el contenido entre paréntesis.
2. **`QuantileStratifiedKFold`:** folds disjuntos y semilla con `np.random.default_rng`.
3. **Normalidad:** Shapiro, D'Agostino, Lilliefors y Anderson con la nueva interfaz; una fila por prueba y columna.
4. **Comparación de modelos:** nombres de columnas explícitos, error si faltan y sin renombrar por posición.
5. **Hash de listas:** codificación sin ambigüedad (por ejemplo, JSON), identificada como versión 2.
6. **Lector y escritor:** mismos formatos en ambos sentidos, opciones que lleguen a pandas y parámetro explícito para la hoja de Excel.
7. **Utilidades de rutas:** separar `ensure_writable(path, replace)` de `require_file(path)`.

### Funcionalidades que faltan

| Funcionalidad | Motivo |
|---|---|
| Folds por grupo o paciente en los cuantiles | Evita que un paciente con varias mediciones quede en entrenamiento y prueba. El parámetro `groups` se acepta, pero se ignora |
| Corrección para comparar modelos con validación cruzada | Los folds comparten datos y no son independientes; Friedman puede exagerar las diferencias. Conviene ofrecer, por ejemplo, la prueba t corregida de Nadeau-Bengio |
| Intervalos de confianza (bootstrap) para las métricas | Hoy solo hay mediana y rango intercuartílico, que describen la variación entre folds, no la incertidumbre |
| Calibración y Brier | Importantes si los modelos van a dar probabilidades clínicas |
| Devolver predicciones por fold en `SklearnSingleEstimator` | Permite calcular métricas nuevas sin reentrenar |
| Lectura de Feather, ODS y TSV | ✔ Feather se puede guardar, pero no leer |
| `with` en las conexiones a base de datos | Garantiza el cierre y permite deshacer cambios si hay un error |
| Registro del hash junto con el contrato | Deja constancia de qué datos se validaron |
| `summarize()` que no imprima | Hoy imprime y devuelve a la vez |

## 8. Decisiones pendientes

El plan usa la columna «Recomendación». Si prefieres otra opción, solo cambia la fase indicada.

| Decisión | Recomendación | Alternativa | Fase |
|---|---|---|---|
| Contratos de columnas | Conservar `DataContract`; ya lo usa `inper/core`. Rescatar la validación de email y de estados como checks | Reparar `ColumnSchema` como dominio puro, con Pandera como adaptador | 6 |
| `QuantileStratifiedKFold` | K-Fold real, y conservar el sorteo actual como `QuantileStratifiedShuffleSplit` | Solo renombrar y arreglar la semilla | 5 |
| Bases de datos | Congelarlas: que se puedan importar, sin `breakpoint()` y marcadas como experimentales | Completarlas o eliminarlas | 1 y 7 |
| Cambios de nombre | Alias con `DeprecationWarning` durante una versión | Cambio directo en todos los proyectos | 3 |

## 9. Plan de modificaciones

Ordenado de menor a mayor impacto en tus proyectos. Cada fase puede publicarse por separado y deja todo funcionando.

| Fase | Contenido | Prioridad | Impacto en proyectos |
|---|---|---|---|
| 0 | Red de seguridad | Alta | Ninguno |
| 1 | Limpieza sin efectos | Alta | Ninguno |
| 2 | Correcciones con la misma firma | Alta | Muy bajo |
| 3 | API nueva y alias | Media | Ninguno; solo avisos |
| 4 | Migrar los proyectos | Media | Cambios de importación |
| 5 | Correcciones que cambian resultados | **Alta, pero controlada** | Cambian nombres y números |
| 6 | Reordenar la arquitectura | Media | Ninguno, si la fase 4 está completa |
| 7 | Eliminaciones | Baja | Rompe lo que no se haya migrado |

> **Mientras llega la fase 5:** revisa a mano los mapas de nombres ya generados (`col_rename`) en busca de columnas con «sin», «con», «o» e «y», y evita `QuantileStratifiedKFold` en resultados nuevos.

### Fase 0. Red de seguridad

- [ ] Crear una etiqueta en `ff98a59` y fijar los proyectos a ella, para que no reciban cambios sin querer.
- [ ] Declarar las dependencias reales, con extras `excel`, `spss`, `db`, `arfs` y `dev`.
- [ ] Actualizar los tests de `DataDescriber`, `compute`, `quantiles` y `converter`; quitar los `breakpoint()` de los tests.
- [ ] Agregar pruebas que fijen el comportamiento actual de lo que usan los proyectos: `file_exists`, `split_ft_cols`, `flatten_params`, `CommonTypesLoader`, `SklearnSingleEstimator`, `generate_table_medians`.

**Terminada cuando:** la suite pasa, salvo los defectos conocidos, marcados como `xfail`.

### Fase 1. Limpieza sin efectos

- [ ] Quitar los tres `breakpoint()` y las importaciones sin uso, empezando por `curses`.
- [ ] Borrar `column_schemas copy.py` y `random_name_4213/`. Antes, guardar la validación de email y de estados.
- [ ] Corregir `api/data/migration.py` para que se pueda importar.
- [ ] Excluir `tests` del paquete; crear `README.md` y `ntxter/__init__.py`.
- [ ] Sustituir `print` por `logging`.

**Terminada cuando:** todos los módulos se importan y el paquete solo contiene `ntxter`.

### Fase 2. Correcciones con la misma firma

- [ ] pingouin: aceptar `p-unc` y `p_unc` (error 4). Desbloquea `to_publish.py`.
- [ ] scipy: corregir KS y `anderson` (5 y 6).
- [ ] `build()` con cualquier identificador (8).
- [ ] Comparación de modelos: trabajar sobre una copia y dar error si las columnas no coinciden (3). `to_publish.py` pasa la columna como `ft_used`: **hay que indicarle los nombres en el mismo cambio**.
- [ ] `binarize_by_zero_ref` debe conservar los valores faltantes. No encontré usos en los tres proyectos.
- [ ] `_check_list_str_type`, `ArrayIndexSlice`, `QueryPandas` sin filtro, recursión de `__getattr__` (17 y 18).
- [ ] Escalador repetido (16), validación de la llave (9), orden estable en `split_ft_cols`.
- [ ] Avisar cuando `safe_init` reciba parámetros desconocidos.

**Terminada cuando:** no quedan `xfail` de estos puntos y `to_publish.py` corre en `~/venvs/base`.

### Fase 3. API nueva y alias

- [ ] Completar `ntxter.api` con todo lo que hoy se importa de `adapters` y `core`.
- [ ] Crear los nombres nuevos y dejar los viejos como alias con aviso:

| Actual | Nuevo |
|---|---|
| `api.data.sanitaze` | `api.data.sanitize` |
| `adapters.data.anonimization`, `BaseAnonimizer` | `anonymization`, `BaseAnonymizer` |
| `PandasFrameSafeFactory`, `PandasFramesSafeFactory` | `PandasFrameSaver`, `PandasFramesSaver` |
| `StringStreamSafe`, `YamlStreamSafe` | `TextSaver`, `YamlSaver` |
| `CommonTypesLoader` / `PandasFrameLoaderFactory` | `PandasFrameLoader` |
| `BaseMetricsContainter` | `BaseMetricsContainer` |
| `ByGrouptIntoMD` | `GroupedMarkdownReport` |
| `PostgreSQLocalConnection` | `PostgreSQLConnection` |
| `build_placesholders`, `_colunm_names_check` | `build_placeholders`, `_column_names_check` |
| `utils.file_exists` | `ensure_writable` y `require_file` |
| `QuantileStratifiedKFold.py`, `BaseEstimator.py` (módulos) | Nombres en minúsculas |

**Terminada cuando:** los proyectos corren sin cambios y solo muestran avisos.

### Fase 4. Migrar los proyectos

- [ ] `inper/core`: cambiar las importaciones a `ntxter.api`. En `DecodeYamlFromFile`, reemplazar el `try/except` invertido por `require_file`.
- [ ] `sx_metabolico_2026`: igual. Quitar `PandasTidyLevelFrame` de `manuscript.py` y `_manuscript.py`, y cambiar `utils.path_check` en `to_publish.py`.
- [ ] Decidir si `pending files` se recupera o se archiva.
- [ ] Declarar ntxter con versión en cada `pyproject.toml`.

**Terminada cuando:** los proyectos corren con `-W error::DeprecationWarning:ntxter` y no importan de `core` ni de `adapters`.

### Fase 5. Correcciones que cambian resultados

Conviene hacer una por versión y registrar el cambio. No mezclarlas con otras fases.

- [ ] **Sanitizador:** crear un mapa `v2` sin palabras vacías. Los perfiles guardados siguen con su `col_rename` original; `v2` solo se usa en datos nuevos.
- [ ] **K-Fold por cuantiles:** K-Fold real y clase aparte para el sorteo. Repetir los experimentos que lo hayan usado. `sx_metabolico_2026` usa `StratifiedKFold` de sklearn y no se ve afectado.
- [ ] **Hash de listas `v2`:** los hashes nuevos no coincidirán con los anteriores. Mantener `v1` para leer lo ya anonimizado.
- [ ] **Lector de Excel:** agregar el parámetro de hoja sin cambiar todavía el valor por defecto, porque `manuscript.py` espera un diccionario.

**Terminada cuando:** hay una comparación antes/después de cada cambio.

### Fase 6. Reordenar la arquitectura

- [ ] Mover todos los contratos a `ports` y dejar en `core` solo tipos, errores y reglas.
- [ ] Crear `application/` con la exploración de variables y la migración; pasar las conexiones como parámetro.
- [ ] Separar `DataContract` (dominio) de su traducción a Pandera.
- [ ] Unificar los registros en `Registry[T]` e igualar las firmas de `save`, `register` y `execute_query`.
- [ ] Quitar polars de `core` y hacer opcionales `arfs` y las bases de datos.
- [ ] Agregar `import-linter` para impedir que `core` vuelva a importar de `ports` o `adapters`.

> **Cuidado con los pickle:** `models_pipelines_service.py` lee de SQLite objetos guardados con pickle, probablemente `BundleTrainTest`. Pickle guarda la ruta del módulo: si se mueve `ntxter.core.data.types` sin dejar un alias, esos datos no se podrán abrir.

**Terminada cuando:** `import-linter` pasa y ningún proyecto necesitó cambios.

### Fase 7. Eliminaciones

Solo después de una versión completa con avisos.

- [ ] Alias de la fase 3 y `core/mlops/partitioning`.
- [ ] `metrics_pairwise.py`, `_column_schemas.py` y su test, `PandasTidyLevelFrame`.
- [ ] `predict` y `validate` vacíos de `SklearnPipelineContainer`, escritura de `.xls`.
- [ ] Bases de datos y migración, si se decide no completarlas.

**Terminada cuando:** la suite y los proyectos pasan sin los nombres viejos. Publicar como versión con cambios incompatibles.
