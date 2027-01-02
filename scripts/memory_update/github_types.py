# SPDX-License-Identifier: Apache-2.0
"""The parts of GitHub replies that collect.py requests."""

from __future__ import annotations

from typing import NotRequired, TypedDict

GitHubAuthor = TypedDict("GitHubAuthor", {"login": str, "__typename": NotRequired[str]})


class GitHubComment(TypedDict):
    author: GitHubAuthor | None
    authorAssociation: str
    body: str


class GitHubReview(GitHubComment):
    state: str


class CommentList(TypedDict):
    totalCount: int
    nodes: list[GitHubComment]


class ReviewList(TypedDict):
    totalCount: int
    nodes: list[GitHubReview]


class GitHubThread(TypedDict):
    path: str
    comments: CommentList


class ThreadList(TypedDict):
    totalCount: int
    nodes: list[GitHubThread]


class GitHubPath(TypedDict):
    path: str


class PathList(TypedDict):
    totalCount: int
    nodes: list[GitHubPath]


class GitHubPullRequest(TypedDict):
    number: int
    title: str
    mergedAt: str | None
    author: GitHubAuthor | None
    files: PathList
    comments: CommentList
    reviews: ReviewList
    reviewThreads: ThreadList


class PageInfo(TypedDict):
    hasNextPage: bool
    endCursor: str


class SearchPage(TypedDict):
    issueCount: int
    pageInfo: PageInfo
    nodes: list[GitHubPullRequest]


class GitHubRepository(TypedDict):
    pullRequest: GitHubPullRequest


class GitHubReply(TypedDict):
    """Each query fills one of the two."""

    search: NotRequired[SearchPage]
    repository: NotRequired[GitHubRepository]


class GitHubFile(TypedDict):
    filename: str
    patch: NotRequired[str]
