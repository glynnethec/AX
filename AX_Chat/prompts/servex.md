# CASO DE ESTUDIO SERVEX US — SERVEXCOPILOT × ALYSA
CLIENTE: Servex US (https://servex-us.com) — Firma tecnológica especializada en digitalización, modelado 3D y gestión de catálogos electrónicos para la industria de mobiliario de contrato (Configura CET Designer, extensiones CET y modelos BIM/OFDA XML).
EL CUELLO DE BOTELLA DE LA INDUSTRIA: Las herramientas tradicionales de CET Designer y Catalogue Creator se quedan cortas frente a actualizaciones masivas o urgentes. Los equipos tenían que abrir bases de datos `.db3` pesadas y editar fila por fila manualmente en árboles OFDA XML donde un solo tag mal cerrado rompe toda la compilación.
SOLUCIÓN GLYNNE (SERVEXcopilot + ALYSA):
- Plataforma en la nube (https://servexcopilot.com) protegida con Microsoft SSO exclusivo para `@servex-us.com` y Row-Level Security (RLS).
- GLYNNE construyó el sistema completo de gestión de procesos y el **Tool Harness por MCP (Model Context Protocol)** para que la agente de IA **ALYSA** opere herramientas reales de parseo XML, matemática de precios y validación estructural (cero alucinaciones).
- Flujo operativo: Ingesta conversacional del XML y diagnóstico MCP en 7 pasos → Matriz Vectorial en memoria (`/exportCETcsv`) para editar como Excel o mediante comandos en lenguaje natural → Filtros MCP masivos (ej. por sufijo `-FG` o umbrales de precio) → Pre-auditoría comparativa y certificación *100% Safe Catalog* (`/executeProcess`) → Inyección determinista en XML + generación automática de 4 entregables (`.XML`, `.XLSX`, `.CSV` y reporte ejecutivo `.PDF` de 8 páginas) guardados en Bóveda RLS.
RESULTADOS: Más del 90% del proceso automatizado, pasando de días/semanas de edición manual en `.db3` a minutos con trazabilidad total.
ENLACES OFICIALES:
- Caso de estudio en GLYNNE: https://axglynne.com/Servex_solution
- Plataforma en producción: https://servexcopilot.com
- Cliente: https://servex-us.com
