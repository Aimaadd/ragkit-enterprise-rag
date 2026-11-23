# Short sovereign-hosting alternative (France): managed PostgreSQL 16 (pgvector), Object Storage
# and Redis on Scaleway. Kubernetes (Kapsule) is assumed to exist; deploy the same Helm chart.
terraform {
  required_version = ">= 1.5"

  required_providers {
    scaleway = {
      source  = "scaleway/scaleway"
      version = "~> 2.40"
    }
  }
}

variable "project_id" {
  type = string
}

variable "region" {
  type    = string
  default = "fr-par"
}

variable "private_network_id" {
  description = "Existing Private Network shared with the Kapsule cluster."
  type        = string
}

variable "raw_bucket_name" {
  type = string
}

variable "db_password" {
  type      = string
  sensitive = true
}

variable "redis_password" {
  type      = string
  sensitive = true
}

provider "scaleway" {
  project_id = var.project_id
  region     = var.region
}

resource "scaleway_rdb_instance" "pg" {
  name              = "ragkit-pg"
  engine            = "PostgreSQL-16"
  node_type         = "DB-GP-S"
  is_ha_cluster     = true
  user_name         = "rag"
  password          = var.db_password
  volume_type       = "bssd"
  volume_size_in_gb = 100

  backup_schedule_frequency = 24
  backup_schedule_retention = 14

  private_network {
    pn_id = var.private_network_id
  }
}

resource "scaleway_rdb_database" "rag" {
  instance_id = scaleway_rdb_instance.pg.id
  name        = "rag"
}

resource "scaleway_object_bucket" "raw" {
  name = var.raw_bucket_name

  versioning {
    enabled = true
  }
}

resource "scaleway_redis_cluster" "redis" {
  name         = "ragkit-redis"
  version      = "7.2.11"
  node_type    = "RED1-XS"
  cluster_size = 3
  user_name    = "ragkit"
  password     = var.redis_password
  tls_enabled  = true

  private_network {
    id = var.private_network_id
  }
}

output "postgres_private_endpoint" {
  value = scaleway_rdb_instance.pg.private_network[0].ip
}

output "raw_bucket_endpoint" {
  value = scaleway_object_bucket.raw.api_endpoint
}

output "redis_private_endpoint" {
  value = tolist(scaleway_redis_cluster.redis.private_network)[0].ips
}
