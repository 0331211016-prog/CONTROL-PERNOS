-- ============================================================
-- Script de creación de la tabla conteo_pernos en Supabase
-- Ejecutar en: Supabase Dashboard > SQL Editor > New query
-- ============================================================

create table if not exists conteo_pernos (
    id bigint generated always as identity primary key,
    fecha timestamp with time zone not null default now(),
    imagen text not null,
    "tamaño" text not null check ("tamaño" in ('Corto', 'Mediano', 'Largo')),
    cantidad integer not null check (cantidad >= 0)
);

-- (Opcional) Habilitar Row Level Security y permitir inserciones
-- desde la app usando la anon key. Ajustar según tus necesidades
-- de seguridad antes de llevar esto a producción.
alter table conteo_pernos enable row level security;

create policy "Permitir insertar conteo_pernos"
on conteo_pernos
for insert
to anon
with check (true);

create policy "Permitir leer conteo_pernos"
on conteo_pernos
for select
to anon
using (true);
