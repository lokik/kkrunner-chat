"""Client setup shared by integration tests."""


def open_job(endpoint, record, **options):
    part_job, part_files = endpoint.open_run_parts(record.execution, record.files, **options)
    part_job.configure_observation(**part_files.observation())
    return part_job, part_files
