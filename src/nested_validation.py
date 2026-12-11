"""Partition guards for inner selection and outer evaluation."""
import pandas as pd


def outer_reserved_ids(roles):
    if not roles.index.is_unique:raise ValueError('Duplicate ship IDs')
    selected=roles.index[roles[['geographic','temporal']].eq('validation').any(axis=1)]
    groups=roles.loc[selected,'encounter_group'].unique()
    return roles.index[roles.encounter_group.isin(groups)]


def guarded_partition(roles,split,reserved,development):
    if not roles.index.is_unique:raise ValueError('Duplicate ship IDs')
    if not roles[split].isin(['train','validation','purged']).all():raise ValueError('Unknown role')
    training=roles.index[roles[split].eq('train')]
    evaluation=roles.index[roles[split].eq('validation')]
    if development:
        training=training[~training.isin(reserved)]
        evaluation=evaluation[~evaluation.isin(reserved)]
    if not len(training) or not len(evaluation):raise ValueError('Empty partition after exclusion')
    if len(training.intersection(evaluation)):raise ValueError('Ship overlap')
    if set(roles.loc[training,'encounter_group']) & set(roles.loc[evaluation,'encounter_group']):raise ValueError('Encounter-group overlap')
    if development and (len(training.intersection(reserved)) or len(evaluation.intersection(reserved))):raise ValueError('Outer labels used in selection')
    return training,evaluation


def validate_selection_ids(selection_ids,reserved):
    forbidden=set(reserved)
    for ids in selection_ids.values():
        if set(ids)&forbidden:raise ValueError('Outer verification ID in selection provenance')
