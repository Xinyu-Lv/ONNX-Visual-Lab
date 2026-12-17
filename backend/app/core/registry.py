"""Operator implementation registry."""

from __future__ import annotations

from typing import Type

from ..operators.base import BaseOperator

_REGISTRY: dict[str, BaseOperator] = {}


def register_operator(cls: Type[BaseOperator]) -> Type[BaseOperator]:
    instance = cls()
    meta = instance.metadata()
    _REGISTRY[meta.op_type] = instance
    return cls


def register_operator_instance(instance: BaseOperator) -> BaseOperator:
    meta = instance.metadata()
    _REGISTRY[meta.op_type] = instance
    return instance


def get_operator(op_type: str) -> BaseOperator | None:
    return _REGISTRY.get(op_type)


def list_demo_op_types() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_all_operators() -> dict[str, BaseOperator]:
    return dict(_REGISTRY)
