# 固定失败前缀重采样，重复 think 减正常 think

每个有两类结果的前缀内，先分别把对应回复的平均 token NLL 梯度取平均，再取重复开标签减单个非空闭合块。若汇总多个前缀，给每个前缀相同权重。用同一 H200 投影空间、完整 19,968 turn 以及历史阻尼重算精确曲率。
单一形状或仅有一条少数类的前缀单独记录。开头两个 token、后续开闭标签、最后一个闭标签之后的文字分别计算。思考正文是剩余 token 的贡献。
附加比较在同一个前缀中区分连续开两次和先闭合空块再重开。它只区分两种重复格式，单独于正常只出现一组标签的比较。

| 对照 | 范围 | 第一个 query | 第二个 query | 梯度余弦 | 排名 Spearman | Top20 重合 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| fresh_even vs fresh_odd | full | fresh_even | fresh_odd | +0.8489 | +0.7447 | 17 |
| fresh_even vs fresh_odd | later_tags | fresh_even | fresh_odd | +0.8477 | +0.8032 | 6 |
| fresh_even vs fresh_odd | body | fresh_even | fresh_odd | +0.6901 | +0.5425 | 0 |
| fresh_even vs fresh_odd | post_thought | fresh_even | fresh_odd | +0.6108 | +0.6179 | 15 |
| archive_overlap vs fresh_overlap | full | archive_overlap | fresh_overlap | +0.8923 | +0.7834 | 17 |
| archive_overlap vs fresh_overlap | later_tags | archive_overlap | fresh_overlap | +0.9483 | +0.9414 | 14 |
| archive_overlap vs fresh_overlap | body | archive_overlap | fresh_overlap | +0.6840 | +0.5429 | 0 |
| archive_overlap vs fresh_overlap | post_thought | archive_overlap | fresh_overlap | +0.7922 | +0.7361 | 12 |
| fresh_double_open vs fresh_reopened | full | fresh_double_open | fresh_reopened | +0.7991 | +0.7138 | 16 |
| fresh_double_open vs fresh_reopened | later_tags | fresh_double_open | fresh_reopened | -0.0967 | -0.1728 | 0 |
| fresh_double_open vs fresh_reopened | body | fresh_double_open | fresh_reopened | +0.7823 | +0.6664 | 3 |
| fresh_double_open vs fresh_reopened | post_thought | fresh_double_open | fresh_reopened | +0.7873 | +0.7646 | 19 |

| 完整分数排名 | turn | 样本题目 | 完整 | 首两 token | 后续标签 | 正文 | 之后文字 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5776 | OAuth1 access token endpoint returns malformed response | +1.767874 | +1.600275 | +0.017133 | +0.110694 | +0.039773 |
| 2 | 1443 | OAuth1 request token endpoint returns wrong HTTP status codes | +1.071730 | +0.787212 | +0.021594 | +0.155320 | +0.107603 |
| 3 | 6831 | MetadataEndpoint.create_metadata_response returns empty dict instead of claims | +0.864675 | +0.817197 | +0.020320 | +0.057927 | -0.030770 |
| 4 | 6498 | get_debug() returns inverted value | +0.795405 | +0.756042 | +0.019079 | +0.017607 | +0.002677 |
| 5 | 2995 | Hybrid grant nonce handling broken after recent changes | +0.759450 | +0.703889 | +0.018613 | +0.053195 | -0.016248 |
| 6 | 3967 | OAuth2 authorization code grant returns empty response body instead of token | +0.756841 | +0.717699 | -0.005773 | +0.016129 | +0.028786 |
| 7 | 17660 | Repository checkout context manager broken after recent changes | +0.750234 | +0.748606 | +0.014171 | +0.023804 | -0.036347 |
| 8 | 18849 | #### Description | +0.747036 | +0.704508 | +0.025074 | +0.041705 | -0.024252 |
| 9 | 1681 | WebApplicationClient.parse_request_uri_response returns empty dict instead of parsed response | +0.721767 | +0.718458 | -0.003658 | -0.031175 | +0.038141 |
| 10 | 2079 | OAuth2 endpoints returning wrong HTTP status codes and silently swallowing exceptions | +0.606092 | +0.554185 | +0.023284 | +0.044067 | -0.015445 |
| 11 | 560 | RequestValidator methods silently fail instead of raising NotImplementedError | +0.574201 | +0.453366 | +0.020115 | +0.023785 | +0.076936 |
| 12 | 7279 | Token introspection endpoint returns incorrect active status and status codes | +0.558900 | +0.513150 | +0.014681 | +0.044489 | -0.013419 |
| 13 | 1027 | Token generation returns incorrect length | +0.547720 | +0.532875 | +0.002466 | +0.025304 | -0.012926 |
| 14 | 2113 | Metadata endpoint returns empty claims and incorrect HTTP status code | +0.489048 | +0.462453 | +0.016281 | +0.021350 | -0.011036 |
| 15 | 6471 | RequestValidator.validate_silent_authorization method doesn't raise NotImplementedError | +0.477122 | +0.408674 | +0.016527 | +0.059560 | -0.007640 |
| 16 | 2313 | HybridGrant response types and nonce validation broken | +0.432897 | +0.455203 | +0.001546 | +0.002903 | -0.026754 |
| 19968 | 4778 | OAuth2 authorization code and refresh token grants broken after recent changes | -1.316246 | -1.463620 | +0.001337 | +0.002065 | +0.143972 |
| 19967 | 18879 | # remove_methods in RedRpc doesn't properly remove methods with a given prefix | -1.269320 | -1.239217 | -0.048239 | +0.022942 | -0.004807 |
| 19966 | 9409 | ImplicitGrant.validate_authorization_request returns None instead of request_info dict | -0.961708 | -0.966167 | -0.033044 | -0.055420 | +0.092923 |
| 19965 | 15395 | AsyncRetrying async iterator returns None instead of self | -0.884420 | -0.693006 | -0.043253 | -0.074150 | -0.074012 |
| 19964 | 7893 | MetadataEndpoint missing BaseEndpoint inheritance breaks functionality | -0.875212 | -1.193281 | +0.026713 | +0.107080 | +0.184275 |
| 19963 | 10788 | OAuth1 Client sign method breaks header and body content-type handling | -0.820306 | -0.945467 | +0.001594 | +0.091642 | +0.031925 |
| 19962 | 6194 | MetadataEndpoint initialization broken - claims not properly set | -0.751232 | -0.881052 | +0.010576 | +0.004206 | +0.115039 |
| 19961 | 3295 | OAuth2 token parsing returns empty dict instead of token data | -0.729659 | -0.768493 | +0.013348 | -0.009251 | +0.034736 |
| 19960 | 7053 | RevocationEndpoint returns response parameters in wrong order | -0.678966 | -0.617089 | -0.029899 | -0.080651 | +0.048672 |
| 19959 | 6105 | RequestValidator safe_characters excludes 'a' causing validation failures | -0.662052 | -0.637543 | -0.014651 | -0.025091 | +0.015232 |
| 19958 | 13908 | IniConfig._sources attribute missing after initialization | -0.648727 | -0.546615 | -0.035013 | -0.029758 | -0.037342 |
| 19957 | 8240 | AccessTokenEndpoint missing create_access_token method | -0.625586 | -0.444369 | -0.067297 | -0.026889 | -0.087031 |
| 19956 | 891 | parse_token_response returns empty dict instead of OAuth2Token | -0.625178 | -0.495428 | -0.046593 | -0.042504 | -0.040654 |
| 19955 | 3016 | RequestValidator methods should raise NotImplementedError instead of returning values | -0.624520 | -0.685849 | -0.008918 | +0.004065 | +0.066181 |
| 19954 | 13787 | **Issue Text** | -0.603987 | -0.621315 | -0.019227 | +0.008800 | +0.027755 |
| 19953 | 14007 | Missing parse_ini function in _parse module causes IniConfig initialization to fail | -0.581913 | -0.577530 | -0.016853 | +0.001354 | +0.011116 |
| 80 | 3609 | Authorization code grant returns empty token response | +0.190981 | -0.031881 | -0.028061 | +0.258643 | -0.007719 |
| 56 | 16220 | # Context manager in BaseRetrying.__iter__ not working correctly | +0.219812 | -0.029461 | +0.003780 | +0.215635 | +0.029857 |
| 137 | 18447 | RepoManager missing __init__ method causes AttributeError | +0.138201 | +0.020365 | +0.000171 | +0.123970 | -0.006306 |
| 278 | 15505 | Async function wrapping returns function object instead of calling it | +0.082293 | -0.037404 | -0.002305 | +0.123121 | -0.001119 |
| 295 | 7935 | RequestTokenEndpoint missing create_request_token_response method | +0.077230 | -0.053542 | +0.002992 | +0.109774 | +0.018007 |

[抽样统计](../think-repeat-same-prefix-sampling/REPORT.md) · [原版 parser 对照](parser-comparison.json) · [排序与实际训练上下文](head-evidence.json) · [全部曲率分数](scores.npz)
