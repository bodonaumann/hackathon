-- Isolate Flowable 7.x ACT_* BPMN engine tables and Process Inspector Flyway tables from public.
CREATE SCHEMA IF NOT EXISTS flowable;
CREATE SCHEMA IF NOT EXISTS inspector;
