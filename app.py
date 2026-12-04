import pandas as pd
import streamlit as st
from recommender import Recommender, GENRE_PER_GENRE

st.set_page_config(page_title='Movie Recommender', page_icon='🍿', layout='wide')

@st.cache_resource(show_spinner='Loading 20M ratings + item matrix (first run only)...')
def get_rec():
    return Recommender()

rec = get_rec()

st.title('🍿 Movie Recommender — MovieLens 20M')
st.caption(f'Candidate pool: **{rec.n_items:,}** movies with ≥200 ratings · '
           f'{len(rec.movies):,} movies in catalogue')

mode = st.sidebar.radio('Mode', ['👤 By User ID',
                                 '🎬 My favourite movies',
                                 '🎭 By genre'])

def show_results(results, score_label='Match score'):
    if not results:
        st.info('No recommendations for this input.')
        return
    df = pd.DataFrame([{'#': i + 1,
                        'Title': r['title'],
                        'Genres': r['genres'],
                        score_label: round(r['score'], 3)}
                       for i, r in enumerate(results)])
    st.dataframe(df, use_container_width=True, hide_index=True)


if mode.startswith('👤'):
    with st.form('user'):
        uid = st.number_input('User ID', min_value=1, value=1, step=1)
        go = st.form_submit_button('Get recommendations', type='primary')
    if go:
        with st.spinner('Scoring...'):
            out = rec.recommend_for_user(int(uid))
        if 'error' in out:
            st.error(out['error'])
        else:
            if out['top_genres']:
                st.markdown(f"**Favourite genres:** {', '.join(out['top_genres'])}")
            if out['five_star_titles']:
                st.markdown('**Loved movies:** ' + ' · '.join(out['five_star_titles']))
            st.subheader(f'Top picks for User {uid}')
            show_results(out['results'])

elif mode.startswith('🎬'):
    with st.form('favs'):
        txt = st.text_area('Your favourite movies, comma-separated',
                           'Toy Story, The Matrix, Inception, Pulp Fiction')
        go = st.form_submit_button('Get recommendations', type='primary')
    if go:
        if not txt.strip():
            st.warning('Enter at least one movie.')
        else:
            with st.spinner('Matching + scoring...'):
                out = rec.recommend_for_favourites(txt)
            if out['skipped']:
                st.warning('Not found: ' + ', '.join(out['skipped']))
            if out['out_of_pool']:
                st.info('Outside the popular pool (ignored): ' +
                        ', '.join(m['title'] for m in out['out_of_pool']))
            if out['in_pool']:
                st.markdown('**Using:** ' + ', '.join(m['title'] for m in out['in_pool']))
            st.subheader('Top picks from your favourites')
            show_results(out['results'])

else:
    with st.form('genre'):
        sel = st.multiselect('Pick genres', rec.known_genres,
                             default=['Action', 'Comedy'])
        go = st.form_submit_button(f'Get top {GENRE_PER_GENRE} per genre', type='primary')
    if go:
        if not sel:
            st.warning('Select at least one genre.')
        else:
            with st.spinner('Scoring per genre...'):
                out = rec.recommend_by_genre(', '.join(sel))
            for g in out['genres']:
                st.subheader(f'{g} — top {GENRE_PER_GENRE}')
                show_results(out['per_genre'][g])